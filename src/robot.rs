use crate::arm::{Arm, GrabVerdict};
use crate::bucket::{self, BucketOutcome};
use crate::camera::UsbCamera;
use crate::chase::{ChaseController, SHORT_MISS_HOLD_FRAMES};
use crate::config;
use crate::detector::Detection;
use crate::image_bridge;
use crate::motor::Motor;
use crate::tpu::{InferTiming, InferenceConfig, ModelInputFormat, YoloModel};
use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;
use std::thread;
use std::time::{Duration, Instant};

static BOOT_T0: OnceLock<Instant> = OnceLock::new();

/// 返回自进程启动（首次调用起算）以来的毫秒数，供启动分段打点与黑匣子共享时间零点。
pub fn boot_elapsed_ms() -> u128 {
    BOOT_T0.get_or_init(Instant::now).elapsed().as_millis()
}

/// 输出启动阶段计时打点：同时写 stderr（串口可见）并经黑匣子同步落盘（`sync_data` + `sys_sync()`），
/// 确保从进程第 1 行到 4 路并行初始化的全部启动计时在直接断电后也能完整保留在 `/root/last_run.log`。
pub fn boot_stage_log(stage: &str, detail: &str) {
    let ms = boot_elapsed_ms();
    let line = format!("[boot +{ms:5}ms] {stage}: {detail}");
    eprintln!("{line}");
    blackbox_log(&line);
}

/// 启动阶段中间打点：写 stderr 并追加写入黑匣子缓冲（不单独触发全盘 `sys_sync()`），
/// 由紧随其后的里程碑 `boot_stage_log`（如 `arm_ready` / `arm_err`）一次 `sys_sync()` 原子落盘，
/// 避免开机并发初始化线程串行争抢 `BLACKBOX_MUTEX` 拖慢启动。
pub fn boot_stage_log_buffered(stage: &str, detail: &str) {
    let ms = boot_elapsed_ms();
    let line = format!("[boot +{ms:5}ms] {stage}: {detail}");
    eprintln!("{line}");
    blackbox_log_with_sync(&line, false);
}

/// 轻量黑匣子日志：设置 `AKARS_FILE_LOG=/root/last_run.log` 时，仅在关键状态切换或
/// 抽样帧追加落盘并立即 `sync_data()` + `sys_sync()` 刷入 ext4（StarryOS 默认无周期 writeback，
/// 且新建文件仅 `fdatasync` 不刷父目录项，必须 `sync()` 才能保证直接断电不丢日志）。
pub(crate) fn blackbox_log(msg: &str) {
    blackbox_log_with_sync(msg, true);
}

/// 串行化多线程（如 4 路并发初始化线程）对 `/root/last_run.log` 的追加写入与全盘 sync。
static BLACKBOX_MUTEX: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// 上一次全盘 sync 的时刻(进程毫秒)。`log_sync_due` 用 CAS 认领下一次 sync。
static BLACKBOX_LAST_SYNC_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// 落盘 sync 限频:`sync_now` 的行也要再等满一个间隔(`LOG_SYNC_MIN_MS`,`AKARS_LOG_SYNC_MS`
/// 可覆盖,0 = 不限频)才真正 sync。每行照常 write 进页缓存;硬断电最多丢最近一个间隔内的
/// 行,由启动脚本的周期 sync 与定时关机前的 sync 负责刷出去。
fn log_sync_due(t_ms: u128) -> bool {
    static INTERVAL_MS: OnceLock<u64> = OnceLock::new();
    let interval = *INTERVAL_MS.get_or_init(|| {
        std::env::var("AKARS_LOG_SYNC_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(LOG_SYNC_MIN_MS)
    });
    if interval == 0 {
        return true;
    }
    let now = t_ms.min(u64::MAX as u128) as u64;
    // last == 0 表示本次进程还没 sync 过:开机打点那几行照旧逐行落盘。
    let last = BLACKBOX_LAST_SYNC_MS.load(Ordering::Relaxed);
    (last == 0 || now.saturating_sub(last) >= interval)
        && BLACKBOX_LAST_SYNC_MS
            .compare_exchange(last, now.max(1), Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
}

/// 追球抽样日志用：仅当 `sync_now=true` 时调用 `sync_data()` + `sync_all()` 刷盘
/// （关键状态切换或每 30 帧，且受 `log_sync_due` 限频），兼顾满 18 FPS 实时性与断电基本不丢日志。
fn blackbox_log_with_sync(msg: &str, sync_now: bool) {
    let path = match std::env::var_os("AKARS_FILE_LOG") {
        Some(v) => {
            if v.is_empty() || v == "0" || v == "off" {
                return;
            }
            std::path::PathBuf::from(v)
        }
        None => {
            if cfg!(test) {
                return;
            }
            std::path::PathBuf::from("/root/last_run.log")
        }
    };
    let _guard = BLACKBOX_MUTEX
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let t_ms = boot_elapsed_ms();
    let line = format!("[{t_ms:6}ms] {msg}\n");
    let open_res = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .or_else(|_| {
            // 兜底：若 rsext4 对 O_APPEND 异常，则回退到普通 write + seek(End)
            std::fs::OpenOptions::new()
                .create(true)
                .write(true)
                .open(&path)
        });
    match open_res {
        Ok(mut file) => {
            let _ = std::io::Seek::seek(&mut file, std::io::SeekFrom::End(0));
            if let Err(err) = file.write_all(line.as_bytes()) {
                eprintln!("[blackbox] write failed ({}): {err}", path.display());
            } else if sync_now && log_sync_due(t_ms) {
                let _ = file.sync_data();
                drop(file);
                crate::linux::sync_all();
            }
        }
        Err(err) => {
            eprintln!("[blackbox] open failed ({}): {err}", path.display());
            let _ = std::fs::write(
                "/tmp/last_run_err.log",
                format!("[{t_ms:6}ms] open {} failed: {err}\n", path.display()),
            );
        }
    }
}

static STOP_REQUESTED: AtomicBool = AtomicBool::new(false);

#[derive(Clone, Debug)]
pub struct RobotConfig {
    pub inference: InferenceConfig,
}

impl Default for RobotConfig {
    fn default() -> Self {
        Self {
            inference: InferenceConfig::default(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum RobotStatus {
    ChaseTennis,
    GrabTennis,
}

/// 抓取序列的各阶段。每段只在进入时发一次底盘/机械臂指令,之后按时间戳推进,
/// 主循环在整段抓取期间照常取帧、推理、打日志(不像脉冲版那样整段 sleep 掉)。
#[derive(Clone, Copy, Debug)]
enum GrabPhase {
    Idle,
    /// 太近:先后退一点再抓,免得把球顶飞。脉冲按墙钟定时一次跑完
    /// (见 `backoff_pulse`),结束立即刹车。
    Backoff,
    /// 后退脉冲后的静止观测窗:车已停住,等 EMA 吃进几帧新读数再复判距离。
    /// 这一段不动,所以帧节奏不会变成位移。
    BackoffSettle {
        until: Instant,
    },
    /// 抓取前盲转微调(补偿爪子相对相机的偏心,方向由 grab_turn_direction 决定)。
    /// 整段在一次调用里按墙钟跑完,见 `blind_turn_sequence`。
    Turn,
    /// 爪子闭合,等伺服到位。
    Closing {
        until: Instant,
    },
    /// 松开,等伺服到位。
    Releasing {
        until: Instant,
    },
    /// 爪子归位,到位后回到追球。
    Homing {
        until: Instant,
    },
}

/// 转向阶段。直道是连续的(不给差速),修正是离散的(脉冲 + 静置)—— 见 servo_step 的注释。
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
enum SteerPhase {
    /// 偏差在车道内:两轮同速走直线。
    Straight,
    /// 跑偏了,正在发修正脉冲;dir = +1 右转 / -1 左转。
    Correcting { until: Instant, dir: i32 },
    /// 脉冲后静置:只走直线,等转动惯性停稳再评估。
    Settling { until: Instant },
}

/// “够近且居中”的抓取门控:EMA 压单帧框抖动,滞回防阈值线来回穿越,
/// 驻留用时间而不是帧数,消除帧率依赖(同一配置应同一距离触发)。
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct GrabGate {
    /// 滤波后的面积比;`0.0` 表示尚未播下种子,第一次观测直接取当帧值。
    ema: f32,
    /// 滞回状态:`ema ≥ grab_area` 进,`< grab_area − band` 出。
    pub(crate) engaged: bool,
    /// 连续满足 `engaged && centered` 的起始时刻;条件断了就清。
    since: Option<Instant>,
}

impl GrabGate {
    /// 把一帧原始面积推进滤波。抓取状态机期间也调用:只观测、不改转向。
    fn observe(&mut self, raw_area: f32, cfg: &config::Config) {
        let alpha = cfg.grab.area_filter_alpha.clamp(0.01, 1.0);
        self.ema = if self.ema > 0.0 {
            alpha.mul_add(raw_area, (1.0 - alpha) * self.ema)
        } else {
            raw_area
        };
    }

    /// 基于外部已滤波面积（如 α-β 观测器输出的 `area_ema`）做滞回 + 驻留判定，
    /// 避免与观测器叠加产生二次滤波滞后。`settled` = 车速已低于 `grab_fire_max_speed`。
    fn step_with_ema(
        &mut self,
        filtered_area: f32,
        centered: bool,
        settled: bool,
        cfg: &config::Config,
        now: Instant,
    ) -> bool {
        self.ema = filtered_area;
        self.step(centered, settled, cfg, now)
    }

    /// 进入抓球线的面积比:预测滑停面积(见 `grab_hold`)达到它就算"够近"。夹在可抓带
    /// `[grab_area, grab_area_max]` 内 —— 停车点取窗口中段,窗口本身仍由那两个阈值定义。
    fn stop_line(cfg: &config::Config) -> f32 {
        let (lo, hi) = (cfg.grab.grab_area, cfg.grab.grab_area_max);
        if hi > lo {
            cfg.grab.grab_stop_area.clamp(lo, lo + 0.9 * (hi - lo))
        } else {
            lo
        }
    }

    /// 停在了带外偏远处:主动放开门控,让纵向闭环再爬一拍。
    fn disengage(&mut self) {
        self.engaged = false;
        self.since = None;
    }

    /// 基于已观测的 ema 做滞回 + 驻留判定,`true` 表示驻留到点可交接抓取。
    /// 驻留只在"够近 && 居中 && 车已停稳"时累计:车还在滑行时面积仍在涨,此刻下爪
    /// 抓到的是滑行结束后的位置,系统性地偏近。
    fn step(&mut self, centered: bool, settled: bool, cfg: &config::Config, now: Instant) -> bool {
        let line = Self::stop_line(cfg);
        // 退出线挂在可抓带下沿之下:车停在带下沿之外一点点时门控要保持 engage,才能在停稳后
        // 判出"停短了"并自适应(`grab_hold`);挂在停车线下则会在那里静默脱钩、反复停短。
        let exit_line = cfg.grab.grab_area * (1.0 - cfg.grab.grab_hysteresis_frac.clamp(0.0, 0.9));
        if self.engaged {
            if self.ema < exit_line {
                self.engaged = false;
            }
        } else if self.ema >= line {
            self.engaged = true;
        }

        if self.engaged && centered && settled {
            let since = *self.since.get_or_insert(now);
            return now.duration_since(since) >= Duration::from_millis(cfg.grab.grab_confirm_ms);
        }
        self.since = None;
        false
    }

    /// 交接/取消/丢球后整体复位:下一颗球的接近要重新计时、重新滤波。
    fn reset(&mut self) {
        *self = Self::default();
    }
}

/// 近距无进展看门狗的状态:自上次取得进展以来的时刻,以及期间的最佳(最小)读数。
#[derive(Clone, Copy, Debug, Default)]
struct ProgressWatch {
    since: Option<Instant>,
    best_z: f32,
    best_off: i32,
    recoveries: u32,
}

/// 丢球/丢桶后的定点扫描状态("转一拍、停一拍"),找球与找桶共用,见 `SCAN_*` 常量。
///
/// 每拍转角与帧率无关:找球时"发了几拍、朝哪边"交给 [`ReturnMemory`] 累计成车头方向;
/// 找桶起手也由它按记忆先连续转掉一大段(`skip_turns`),剩下的才逐拍扫。
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ScanSearch {
    /// 扫描转向:+1 左转 / −1 右转;0 = 还没起扫(由调用方按目标最后出现的一侧定)。
    pub(crate) dir: i32,
    /// 有值 = 正在停稳看画,值是截止时刻;None = 空闲,下一次 `step` 起转。
    dwell_until: Option<Instant>,
    dwell_frames: u8,
    /// 本轮搜索已转的拍数(不带符号;找桶起手的连续转按拍数计入):满一圈触发挪车。
    turn_steps: u16,
    /// 本轮搜索逐拍发出的转拍数(不含连续转):方向记忆按拍累计车头方向。
    spins: u16,
    moves: u8,
}

impl ScanSearch {
    /// 看到目标了:本轮计数清零,方向留给下一次搜索。
    pub(crate) fn stop(&mut self) {
        self.dwell_until = None;
        self.dwell_frames = 0;
        self.turn_steps = 0;
        self.spins = 0;
        self.moves = 0;
    }

    /// 找桶起手先连续转掉了 `steps` 拍:计入本轮拍数,满一圈才挪车。
    pub(crate) fn skip_turns(&mut self, steps: u16) {
        self.turn_steps = self.turn_steps.saturating_add(steps);
    }

    /// 本轮搜索逐拍发出的转拍数(不含连续转)。
    pub(crate) fn spins(&self) -> u16 {
        self.spins
    }

    /// 起扫/续扫时先停一拍看清眼前,别先转过去。
    pub(crate) fn look_first(&mut self, dwell_ms: u64) {
        self.dwell_until = Some(Instant::now() + Duration::from_millis(dwell_ms));
        self.dwell_frames = 0;
    }

    /// 本轮搜索已转的拍数(不带符号)。
    pub(crate) fn turn_steps(&self) -> u16 {
        self.turn_steps
    }

    /// 本轮搜索已挪车的次数。
    #[cfg(test)]
    pub(crate) fn moves(&self) -> u8 {
        self.moves
    }

    /// 推进一帧。`left_wheels` 是"左转一拍"的两轮指令(右转取相反数);每转满 `move_every`
    /// 拍调一次 `on_move` 挪车(调用方决定倒车还是前进),挪完同样停稳再看。
    pub(crate) fn step<F>(
        &mut self,
        motor: &mut Motor,
        now: Instant,
        cfg: &config::Config,
        left_wheels: (i32, i32),
        move_every: u16,
        mut on_move: F,
    ) where
        F: FnMut(&mut Motor, u8),
    {
        let dwell_ms = cfg.chassis.scan_dwell_ms.max(1);
        if let Some(until) = self.dwell_until {
            motor.hard_stop();
            self.dwell_frames = self.dwell_frames.saturating_add(1);
            if now < until || self.dwell_frames < 2 {
                return;
            }
            self.turn_steps += 1;
            if move_every > 0 && self.turn_steps % move_every == 0 {
                self.moves = self.moves.saturating_add(1);
                on_move(motor, self.moves);
                motor.hard_stop();
                self.look_first(dwell_ms);
                return;
            }
        }
        // 起转一拍:墙钟脉冲,转完立刻刹住(脉冲长度不能由帧节奏决定)。
        let (l, r) = scan_wheels(left_wheels, self.dir);
        self.spins = self.spins.saturating_add(1);
        drive_for(motor, l, r, cfg.chassis.scan_spin_ms);
        motor.hard_stop();
        self.look_first(dwell_ms);
    }

    #[cfg(test)]
    fn is_in_dwell(&self) -> bool {
        self.dwell_until.is_some()
    }

    /// 还要停稳多久(毫秒);不在停稳中为 `None`。仅供测试。
    #[cfg(test)]
    pub(crate) fn dwell_left_ms(&self) -> Option<u128> {
        self.dwell_until
            .map(|until| until.saturating_duration_since(Instant::now()).as_millis())
    }
}

/// 扫描一拍的两轮指令:`left_wheels` 是左转,右转取相反数。
pub(crate) fn scan_wheels(left_wheels: (i32, i32), dir: i32) -> (i32, i32) {
    let sign = if dir >= 0 { 1 } else { -1 };
    (left_wheels.0 * sign, left_wheels.1 * sign)
}

/// 找桶起手"回到来时的桶"的方案:朝哪一侧转、目标相对车头的方位(度,左正)、预计几拍
/// 转到、先不停看连续转多少毫秒。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ReturnPlan {
    pub(crate) dir: i32,
    pub(crate) bearing_deg: i32,
    pub(crate) expect_steps: u16,
    pub(crate) jump_ms: u64,
}

/// "回到来时的桶"的相对位姿记忆(第 15 次修改)。
///
/// 以"出发位形"为参照系:投完桶倒退停住时(或开机时)车在原点、车头沿 x 轴,目标(来时的桶 /
/// 发车点)的位置也记在这个系里。此后不看桶,只累计车自己的运动 —— 找球每扫一拍转
/// `360/scan_steps_per_turn` 度;看到球时记下车的位姿和球的方位、距离;抓到球时认为车已经
/// 沿那个方向开到球旁。抓到球那一刻目标相对车头的方位就有了,找桶先朝那边连续转掉一大段。
/// 车上没有里程计/陀螺仪,每拍转角、球的距离都是估的,所以这套记忆只定方向和大致幅度,
/// 最后仍靠定点扫描闭环找到桶。
#[derive(Clone, Copy, Debug)]
pub(crate) struct ReturnMemory {
    /// 车在出发系里的位姿:x 前(米)、y 左(米)、psi 车头方向(度,左正)。
    x: f32,
    y: f32,
    psi: f32,
    /// 目标(来时的桶 / 发车点)在出发系里的位置;`None` = 方位不明,找桶退回普通扫描。
    target: Option<(f32, f32)>,
    /// 出发后找球挪过车,或扫了很多拍:里程和每拍转角都只有粗估,掉头幅度收着点。
    moved: bool,
    /// 出发以来找球扫的拍数。
    spins: u16,
    /// 正在追的球:看到那一刻车的位姿,和球相对车头的方位角(度,左正)、距离(米)。
    ball: Option<SeenBall>,
    /// 自上次累计运动以来还没见过球:下一帧看到球就记一笔。
    awaiting: bool,
}

#[derive(Clone, Copy, Debug)]
struct SeenBall {
    x: f32,
    y: f32,
    psi: f32,
    beta: f32,
    range: f32,
}

impl Default for ReturnMemory {
    /// 开机:车在发车点,车头朝前;第一个目标是发车点本身(两个桶分别在发车线两侧)。
    fn default() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            psi: 0.0,
            target: Some((0.0, 0.0)),
            moved: false,
            spins: 0,
            ball: None,
            awaiting: true,
        }
    }
}

impl ReturnMemory {
    /// 投完桶倒退停住:车在原点、车头背着桶,桶在车尾后 `behind_m` 米。
    pub(crate) fn at_bucket(&mut self, behind_m: f32) {
        *self = Self::default();
        self.target = Some((-behind_m.max(0.0), 0.0));
    }

    /// 自上次累计运动以来还没见过球(下一帧看到球要记一笔)。
    fn awaiting_ball(&self) -> bool {
        self.awaiting
    }

    /// 找球时挪过车,或扫了很多拍(里程、每拍转角都只有粗估)。
    fn was_moved(&self) -> bool {
        self.moved
    }

    /// 扫描转了一拍(`dir`:+1 左 / −1 右)。
    fn turned(&mut self, dir: i32, step_deg: f32) {
        self.psi = wrap_deg(self.psi + dir as f32 * step_deg);
        self.spins = self.spins.saturating_add(1);
        self.awaiting = true;
    }

    /// 找球满一圈挪了一次车:沿车头方向走了 `metres` 米(倒车为负,里程是粗估)。
    fn travelled(&mut self, metres: f32) {
        if metres.abs() < 0.02 {
            return;
        }
        let (s, c) = self.psi.to_radians().sin_cos();
        self.x += metres * c;
        self.y += metres * s;
        self.moved = true;
        self.awaiting = true;
    }

    /// 看到球:记下此刻车的位姿和球的方位、距离。上一颗没抓到就丢了的话,认为车已经开到了它旁边。
    fn sees_ball(&mut self, beta_deg: f32, range_m: f32) {
        self.commit_ball();
        self.ball = Some(SeenBall {
            x: self.x,
            y: self.y,
            psi: self.psi,
            beta: beta_deg,
            range: range_m,
        });
        self.awaiting = false;
    }

    /// 车已开到球旁:沿"车头方向 + 球的方位"走过去,停下时球在车前 `RETURN_BALL_STOP_M` 米。
    /// 看到它之后车还转过的角度、挪过的位移(丢了它再找球)照算在新位姿上。
    fn commit_ball(&mut self) {
        if let Some(b) = self.ball {
            let heading = wrap_deg(b.psi + b.beta);
            let (s, c) = heading.to_radians().sin_cos();
            let d = (b.range - RETURN_BALL_STOP_M).max(0.0);
            self.x = b.x + d * c + (self.x - b.x);
            self.y = b.y + d * s + (self.y - b.y);
            self.psi = wrap_deg(heading + wrap_deg(self.psi - b.psi));
            self.ball = None;
        }
    }

    /// 记忆里车的位姿 (x, y, psi)。仅供测试。
    #[cfg(test)]
    fn pose(&self) -> (f32, f32, f32) {
        (self.x, self.y, self.psi)
    }

    /// 抓到球了,该找桶。`lead_deg` 是连续转给逐拍扫留的角度:连续转加上刹车余转也不能把桶
    /// 转出画面,宁可停下再补一两拍 —— 转过头了要绕近一整圈才绕得回来。
    pub(crate) fn plan(&mut self, step_deg: f32, lead_deg: f32) -> Option<ReturnPlan> {
        self.commit_ball();
        let (tx, ty) = self.target?;
        let (dx, dy) = (tx - self.x, ty - self.y);
        if dx * dx + dy * dy < 0.01 {
            return None; // 目标就在脚下,没有方位可言
        }
        let bearing = wrap_deg(dy.atan2(dx).to_degrees() - self.psi);
        let step_deg = step_deg.max(1.0);
        let uncertain = self.moved || self.spins >= RETURN_UNCERTAIN_SPINS;
        let (lead, cap_ms) = if uncertain {
            (
                lead_deg.max(RETURN_JUMP_LEAD_UNCERTAIN_DEG),
                RETURN_JUMP_MAX_UNCERTAIN_MS,
            )
        } else {
            (lead_deg, RETURN_JUMP_MAX_MS)
        };
        let jump_ms = ((bearing.abs() - lead.clamp(0.0, 120.0)).max(0.0)
            / RETURN_CONT_DEG_PER_S
            * 1000.0)
            .min(cap_ms as f32) as u64;
        Some(ReturnPlan {
            dir: if bearing >= 0.0 { 1 } else { -1 },
            bearing_deg: bearing.round() as i32,
            expect_steps: (bearing.abs() / step_deg).round() as u16,
            jump_ms,
        })
    }
}

/// 球相对车头的方位角(度,左正):球心偏离画面中线多少像素 → 偏多少度。
fn ball_sighting(ball_cx: i32, image_w: i32, range_m: f32) -> (f32, f32) {
    let focal = RETURN_CAM_FOCAL_PX * image_w as f32 / REFERENCE_FRAME_WIDTH;
    let beta = -((ball_cx - image_w / 2) as f32).atan2(focal).to_degrees();
    (beta, range_m)
}

/// 角度折到 (−180°, 180°]。
fn wrap_deg(mut deg: f32) -> f32 {
    deg = (deg + 180.0).rem_euclid(360.0) - 180.0;
    if deg == -180.0 {
        180.0
    } else {
        deg
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct RobotState {
    status: RobotStatus,
    area_ratio: f32,
    ball_cx: i32,
    // “够近且居中”门控(滞回+时间窗),滤波由 α-β 状态观测器统一供给。
    pub(crate) gate: GrabGate,
    // 双轴闭环追球控制器（α-β 状态观测器 + 纵向平方根制动 PD + 横向微分阻尼 PD）。
    pub(crate) chase: ChaseController,
    // 上一帧时间戳，用于计算真实采样间隔 dt 供观测器估速。
    last_frame_at: Option<Instant>,
    // 追球状态边沿与原地转静摩擦卡死计数（用于黑匣子事件触发与原地转破静摩擦自救）。
    prev_engaged: bool,
    prev_steer_phase: u8,
    prev_hard_stop: bool,
    // 原地转"卡死"计数:跨脉冲保持,只在偏差真的变了的时候才衰减 —— 按相位清零会让
    // 加成永远停在第一档(实测:每个脉冲 1 帧、离开 Correcting 就清零,18 秒原地不动)。
    turn_stall_frames: u8,
    // 上一个原地转脉冲起点处的偏差,用于逐脉冲比较"转起来了没有"。
    pivot_ref_offset: Option<i32>,
    // 上一帧球心相对对准列的偏差,用于"车头还在摆"判定(下爪要等余转停住)。
    last_hold_offset: Option<i32>,
    // 追球横向转向斜坡状态（cmd 单位），把阶跃脉冲变为柔和连续过渡，消除左右甩头。
    smooth_turn: f32,
    // 丢球搜索软启动计数（0→3 帧平滑起转，避免左右突跳）。
    search_ramp: u8,
    // 本次抓取已执行的 Backoff 重试次数,`start_grab` 清零。
    backoff_retries: u32,
    // 最近一帧球框底边是否已贴出画面(球出镜头)。裁切区里面积读数不可信,
    // Backoff 复判把它当独立的"仍然太近"信号用。
    ball_clipped: bool,
    // 连续漏检帧数;在宽限期内先保持不动等球重现,超过阈值才判定真丢并搜索。
    miss_count: i32,
    // 转向阶段:直线 / 修正脉冲 / 静置。
    steer_phase: SteerPhase,
    // 抓取状态机当前阶段。
    grab_phase: GrabPhase,
    // 近距无进展看门狗。
    watch: ProgressWatch,
    // 「抓起来 → 追蓝桶 → 放进桶」流程的状态机。
    bucket: bucket::BucketTrack,
    // 丢球后的定点扫描。
    pub(crate) scan: ScanSearch,
    // 第15次修改:"回到来时的桶"的相对位姿记忆(找球时累计自己的运动,抓到球时算出桶的方位)。
    ret: ReturnMemory,
    // 最近一帧被采纳的目标球面积比:近距目标连续性判据的"上一帧"。
    track_area: f32,
    // 连续被判"切到远处小球"的帧数;超过宽限帧数就承认近球真丢了。
    switch_frames: i32,
    // 进入"够近且居中"的第一帧时刻:抓/退的决策要等车从这一刻起真正停住。
    hold_since: Option<Instant>,
    // 滤波后的接近速度(m/s),只供 `grab_hold` 算预测滑停点。
    v_stop: Option<f32>,
    // 预测滑行距离的缩放(1 = 按制动模型):停短了就减半、停进"太近"就加半。实际滑行随帧率/电量/
    // 地面变(调试模式 5~8fps 一帧就 0.15~0.2s,比赛模式帧率高一倍),是底盘属性,整场保留。
    lead_scale: f32,
    // 第14次修改:最近 SPEED_RECENT_TTL_MS 内两帧斜率法测到的最大接近速度(m/s)及其时刻。
    speed_recent: f32,
    speed_recent_at: Option<Instant>,
    // 观测器位置的历史(上一帧、上上帧的 时刻+距离),取斜率用。
    z_prev: Option<(Instant, f32)>,
    z_prev2: Option<(Instant, f32)>,
    // 后退观测窗:本帧与上一帧的原始面积比、连续稳定帧数。
    backoff_raw: Option<f32>,
    backoff_raw_prev: Option<f32>,
    backoff_stable: u8,
    // 下一发后退脉冲的时长(ms):第一发取 `grab_backoff_ms`,没退够逐发加长。
    backoff_ms: u64,
    // 后退复判时球心是否偏离对准列:偏离就不在这里抓(爪子落点偏),回追球重新对准。
    backoff_offcentre: bool,
    // 第14次修改:停稳后的精对准(`fine_aim_step`)。已发的原地转脉冲数、转速加成、起算时刻、
    // 上一发起点的偏差与通电时长、实测增益,以及进线后最近两帧的偏差("车头已停住"要连续两帧几乎不变)。
    aim_pulses: u8,
    aim_boost: i32,
    aim_since: Option<Instant>,
    aim_ref: Option<i32>,
    aim_ms: u64,
    aim_gain: f32,
    aim_prev: [Option<i32>; 2],
}

impl Default for RobotState {
    fn default() -> Self {
        Self {
            status: RobotStatus::ChaseTennis,
            area_ratio: 0.0,
            ball_cx: 0,
            gate: GrabGate::default(),
            chase: ChaseController::new(),
            last_frame_at: None,
            prev_engaged: false,
            prev_steer_phase: 0,
            prev_hard_stop: false,
            turn_stall_frames: 0,
            pivot_ref_offset: None,
            last_hold_offset: None,
            smooth_turn: 0.0,
            search_ramp: 0,
            backoff_retries: 0,
            ball_clipped: false,
            miss_count: 0,
            steer_phase: SteerPhase::Straight,
            grab_phase: GrabPhase::Idle,
            watch: ProgressWatch::default(),
            bucket: bucket::BucketTrack::default(),
            scan: ScanSearch::default(),
            ret: ReturnMemory::default(),
            track_area: 0.0,
            switch_frames: 0,
            hold_since: None,
            v_stop: None,
            lead_scale: 1.0,
            speed_recent: 0.0,
            speed_recent_at: None,
            z_prev: None,
            z_prev2: None,
            backoff_raw: None,
            backoff_raw_prev: None,
            backoff_stable: 0,
            backoff_ms: 0,
            backoff_offcentre: false,
            aim_pulses: 0,
            aim_boost: 0,
            aim_since: None,
            aim_ref: None,
            aim_ms: 0,
            aim_gain: 0.0,
            aim_prev: [None, None],
        }
    }
}

impl RobotState {
    /// 纵向破冰前馈只在直道帧积累;原地转脉冲帧与静置帧保持不累加(也不清零)。
    pub(crate) fn steer_allows_creep(&self) -> bool {
        matches!(self.steer_phase, SteerPhase::Straight)
    }

    /// 当前转向相位编号(0 直道 / 1 修正脉冲 / 2 静置),供仿真台架打点。
    #[cfg(test)]
    pub(crate) fn steer_phase_id(&self) -> u8 {
        match self.steer_phase {
            SteerPhase::Straight => 0,
            SteerPhase::Correcting { .. } => 1,
            SteerPhase::Settling { .. } => 2,
        }
    }

    /// 一次抓取结束、或看门狗判定卡死之后回到追球:清掉门控/转向/观测器这些"这一颗球"的状态,
    /// 保留底盘属性(学到的近距爬行指令,见 `ChaseController` 的 `creep_cmd`)。
    pub(crate) fn begin_chase(&mut self) {
        self.gate.reset();
        self.chase.reset();
        self.prev_engaged = false;
        self.prev_steer_phase = 0;
        self.prev_hard_stop = false;
        self.turn_stall_frames = 0;
        self.pivot_ref_offset = None;
        self.last_hold_offset = None;
        self.hold_since = None;
        self.v_stop = None;
        self.track_area = 0.0;
        self.switch_frames = 0;
        self.speed_recent = 0.0;
        self.speed_recent_at = None;
        self.z_prev = None;
        self.z_prev2 = None;
        self.backoff_stable = 0;
        self.aim_reset();
        self.smooth_turn = 0.0;
        self.steer_phase = SteerPhase::Straight;
        self.watch = ProgressWatch::default();
    }

    /// 清掉停稳后精对准的进度(发数/加成/计时):一次进线只算一回,门控放开或重新追球就重来。
    fn aim_reset(&mut self) {
        self.aim_pulses = 0;
        self.aim_boost = 0;
        self.aim_since = None;
        self.aim_ref = None;
        self.aim_ms = 0;
        self.aim_gain = 0.0;
        self.aim_prev = [None; 2];
    }
}

// 参考帧宽度。像素类阈值(如中心死区)以此为基准按分辨率缩放,保证不同分辨率下行为一致。
pub(crate) const REFERENCE_FRAME_WIDTH: f32 = 640.0;
// 基础中心死区(像素,基于 640 宽)。球中心偏离画面中心在此范围内即视为“已居中”,不再转向,避免对着中心反复微调。
pub(crate) const CENTER_MARGIN: i32 = 50;
// 中心死区随接近放大的系数。有效死区 = CENTER_MARGIN × (1 + 此值 × area_ratio);
// 抓球前不再追求亚像素级居中(抓取自带左转补偿),近处放宽容差直接消除小幅 hunting。
pub(crate) const MARGIN_PROXIMITY_GAIN: f32 = 2.0;

// ── 直线锁定(lane keeping) ───────────────────────────────────────────────
// 三轮车(前二主动轮 + 后一从动轮),相机落在主动轮连线上 ⇒ 两轮同速下发就是严格直线
// (同样的 PWM 给到两侧,ESP32 各自的转速 PID 会把它保持住)。
//
// 转向只在**跑偏**时发生:偏差超过 BREAK 起一个修正脉冲,脉冲结束(或刹车/过头)后静置
// 一段时间,再回到直线段重新评估。直道阶段一个差速都不给,所以不会"扭着过去"。
// 三个抗摆头的机制缺一不可:
//   1. 车道滞环(只在真跑偏时动作,不给检测抖动任何反应);
//   2. 脉冲 + 静置(离散校正,不在运动中去测量);
//   3. 预测刹车(用上一帧的行程量提前收油)。
pub(crate) const LANE_BREAK_PX: i32 = 80;

// ── 修正脉冲(跑偏后的离散校正) ──────────────────────────────────────────
// **幅值恒定、时长正比于偏差** —— 对"最小动作就是一大格"的底盘来说,这是唯一能做出
// 细修正的办法:用时间平均,而不是用更小的幅值(后者会被死区映射吃掉/转不动)。
// 时长沿用原 TURN_PULSE_* 那套(clamp 后 55~250ms),它们本来就是调出来的。
//
// 幅值分两档 —— 两种修正的手感不是一回事,实测结论也不同:
//   - 原地转(近处,bias = 0):22 = 原代码 TURN_SPEED,实测能转,别再动;
//   - 差速段(远处,bias > 0):同一个 22 会甩出一个又大又快的弧(外轮 forward+22),
//     到头来"幅度过大",所以单独给小一档。调它**不会**影响原地转。
//
// 这两个是**角速度**(转多少),不是行进速度(跑多快)。想提速别加它们 ——
// 加了只会甩得更猛、过头更多,而车并不会更快到球跟前。
//
// ── 帧率补偿(22 → 20) ─────────────────────────────────────────────────
// 上面那套是按 25fps 标定的,实测主循环只有 18fps。帧间隔 40ms → 55.6ms,脉冲结束
// 之后到下一帧决策之间的"滑行"多转 39%,这正是过头的来源,所以原地转速要按比例下调。
//
// 两条算法给的是同一个数:
//   1. 帧率等比:  22 × 18/25 = 15.84
//   2. 总转角不变: R' = R × (T+40)/(T+55.6),T∈[55,250] → 18.9 ~ 20.9
// 两者下沿都跌破实测静摩擦下限 20(见上面 CHASE_SPEED 那段的下限约束),
// 所以托底取 20 —— 更低的转速会"看着在下令、车不动"。
pub(crate) const TURN_PULSE_SPEED: i32 = 20;
pub(crate) const TURN_PULSE_SPEED_DIFF: i32 = 10;
pub(crate) const TURN_PULSE_GAIN_MS: f32 = 250.0;
pub(crate) const TURN_PULSE_MIN_MS: u64 = 55;
pub(crate) const TURN_PULSE_MAX_MS: u64 = 250;
// ── 第14次修改:近距原地转脉冲按墙钟定时 ──
// 上面那套修正脉冲由逐帧相位推进:指令被 ESP32 保持到下一帧才换,名义 45ms 实际通电一整个帧周期
// (调试模式 55~180ms),一发让球心在画面里走 60~350px,而它要修的偏差常常只有 25~55px —— 必然过冲。
// 现在近距(球已大到 turn_inplace_area、或已进线)的原地转脉冲用 `drive_for` 按墙钟跑完,时长与偏差
// 成正比,夹在这两个值之间;更长的脉冲(大方位角对准)仍走原来的逐帧相位(那样可以按帧提前刹车)。
pub(crate) const NEAR_PULSE_MIN_MS: u64 = 25;
pub(crate) const NEAR_PULSE_MAX_MS: u64 = 70;
// 脉冲后的静置:这段时间只走直线、不评估不修正,等转动惯性停稳再采下一帧。
//
// 这不是"低帧率时代遗留的 sleep",**而是相位裕度**:20fps + 约一帧延迟下,如果边转边测,
// 读到的偏差永远是"上一帧的旧值 + 这一帧还在转"的叠加,于是必然过头、左右摆。
// 摆头是在把这段静置删掉、改成"每帧连续修"之后才出现的 —— 别再把这条去掉。
pub(crate) const CORRECT_SETTLE_MS: u64 = 100;
// 预测刹车的收油点:剩余偏差 ≥ 此值 × “一帧行程”时继续转,≤ 1 个行程时提前结束脉冲。
// 2.0 = 多留一个行程的余量,抵掉轮子减速本身也要时间这件事。
pub(crate) const BRAKE_TRAVEL_MARGIN: f32 = 2.0;
// 接近阻尼下限。原地旋转时越近的球在画面里划过越快;
// 脉冲时长 × clamp(1 - area_ratio, 此值, 1),球越大(越近)脉冲压得越短,避免近处过冲。
pub(crate) const PROXIMITY_DAMP_MIN: f32 = 0.35;

// 原地转的距离阈值。area_ratio ≥ 此值时,修正脉冲把前进分量丢掉,两轮等幅反向
// (±TURN_PULSE_SPEED)—— 只转不走,免得近距离"边转边顶",用前进量把偏差推成位移。
// 两轮的差仍是 2×TURN_PULSE_SPEED,所以角速度不变,少的只是前冲。
// 直线/静置段不走这里(照常按 approach_speed 前进),所以接近不会因此停住。
pub(crate) const TURN_INPLACE_AREA: f32 = 0.20;

// ── 接近速度分级(面积比越大越近,越慢) ──────────────────────────────────
// 静止球场景下最直接的提速手段:远处快跑,近了减速,免得冲到跟前才发现要抓。
// 下限约束:20 是实测能推得动整车的最低档,低于它会"看着在下令、车不动"
// (映射后 PWM 太小,过不了静摩擦)。所以 NEAR 只能往上加,不能往下减。
// 上限约束:25cm 小车从 50cm 外冲过来刹不住,分级的意义就是提前把速度收下来 ——
// 越靠下的一档越要保守,冲过头是直接顶飞球。
//
// 映射后的实际 PWM(speed → map_deadzone(min_speed=15) → ×speed_scale 85%):
//   40 → 40% / 32 → 34% / 26 → 30%      (满量程 85%)
// 改之前是 26/22/20 → 30%/28%/26%,三档全挤在满量程三分之一附近 —— 这就是车慢的根源,
// 提速的空间一直在,只是当初按"能推到球就行"调的。
pub(crate) const CHASE_FAR_AREA: f32 = 0.15;
pub(crate) const CHASE_MID_AREA: f32 = 0.30;
pub(crate) const CHASE_SPEED_FAR: i32 = 40;
pub(crate) const CHASE_SPEED_MID: i32 = 32;
pub(crate) const CHASE_SPEED_NEAR: i32 = 26;

// ── 抓取状态机各段时长(按帧推进,不再阻塞主循环) ────────────────────────
// 抓取起手"太近→再退"的第一发脉冲时长(ms)。第14次修改起它只是第一小步:停稳后读数说没退够,
// 下一发按 `BACKOFF_ESCALATE` 加长(12-19 晚实测旧的一发 100ms 就退 2.9cm,几乎必然退出可抓带)。
pub(crate) const GRAB_BACKOFF_MS: u64 = 50;
// 抓取前每次盲转微调的时长。
pub(crate) const GRAB_TURN_MS: u64 = 250;
// 两次盲转微调之间的停稳间隔,以及爪子各动作后的等待。
pub(crate) const GRAB_TURN_GAP_MS: u64 = 100;
pub(crate) const GRAB_CLOSE_MS: u64 = 200;
pub(crate) const GRAB_RELEASE_MS: u64 = 100;
pub(crate) const GRAB_HOME_MS: u64 = 100;

// 球框面积占画面比 ≥ 此值 → 认为“够近可抓”,是触发抓取的主要距离阈值。
pub(crate) const GRAB_AREA: f32 = 0.40;
// 面积比 ≥ 此值 → “太近了”,先后退一点再抓,避免撞飞球。必须 > GRAB_AREA。
pub(crate) const GRAB_AREA_MAX: f32 = 0.55;

// 抓取前小幅盲转微调的次数(补偿爪子相对相机的安装偏心,把球挪到爪子正前方)。
pub(crate) const GRAB_TURN_COUNT: i32 = 3;
// 确认驻留窗(时间):"够近且居中"须连续保持这么久才真正执行抓取。用时间不用
// 帧数:帧数窗在 11fps 与 18fps 下驻留差近一倍,抓取距离会跟着相机卡跑。
pub(crate) const GRAB_CONFIRM_MS: u64 = 300;
// 面积比 EMA 系数:越大越贴当帧,越小越平滑(滞后 ≈ 1/α 帧)。单帧框宽/高
// 被量化和回归噪声抖动 ±几 px,直接比阈值会让确认计时反复复位。
pub(crate) const AREA_FILTER_ALPHA: f32 = 0.4;
// 触发线的滞回带宽,按 GRAB_AREA 的比例计:ema ≥ 阈值进 engage,< 阈值×(1−此值)
// 才退出。带内抖动不清计时,防阈值线来回穿越造成的抖档。
pub(crate) const GRAB_HYSTERESIS_FRAC: f32 = 0.1;
// 抓取起手"太近→再退"的重试上限;封顶后仍判太近(或在裁切区)就放弃本次抓取
// 回追球重新逼近,不再硬着头皮盲转。
pub(crate) const GRAB_BACKOFF_RETRY_MAX: u32 = 2;
// 球底"出镜头"判定的贴边余量(px):bbox 底边距画面底边不足此值即视为已被裁。
// 进入裁切区后面积比不再满足 1/z²、读数失真,唯一安全动作是后退脱离。
pub(crate) const BOTTOM_CLIP_PX: f32 = 4.0;
// 球框长宽差判裁切的阈值(px):球是刚体球,正常成像 w≈h(实测全框时差 ≤8px);
// 底部被画面边缘削掉后框高变矮,w−h 拉开(实测 8.4cm 贴脸裁切时 395×339,差 56px)。
// 比贴边信号更早也更稳,两条信号取并。
pub(crate) const BOTTOM_CLIP_ASPECT_PX: f32 = 20.0;
// 盲转脉冲期间重发目标速度的间隔(ms)。ESP32 锁存目标速度,重发是失效保护;
// 但脉冲的结束点必须由墙钟决定,不能靠"下一帧再发停止指令"。
const BLIND_TURN_RESEND_MS: u64 = 50;
// 丢失宽限帧数。看到过球后若漏检,先原地保持不动等它重现,连续漏检超过此值才判定真丢并开始搜索,
// 避免转向时的偶发漏检(运动模糊/擦边)立刻触发盲搜把球搞丢。
pub(crate) const LOST_GRACE_FRAMES: i32 = 8;

// 没检测到球时原地慢转搜索的速度。转得快=扫过一圈快,但盲转过头会甩过球再转回来,
// 所以它是"够快能扫到"的档,不是越快越好。
//
// ── 帧率补偿(24 → 20) ─────────────────────────────────────────────────
// 搜索是**连续旋转**(不是脉冲),所以"转过头"的量 = 转速 × 从球入画面到控制生效的
// 那几个帧。帧率 25→18 后帧间隔 40ms→55.6ms,同样的转速下这段多转 39% —— 这就是
// "球在眼前还是被甩过去"的来源,所以转速要按比例下调。
//   帧率等比: 24 × 18/25 = 17.28
// 下沿仍受实测静摩擦下限 20 约束(见上面 CHASE_SPEED 那段),故托底取 20。
pub(crate) const IDLE_SPEED: i32 = 20;
// 抓取前盲转微调的速度。**别单独动它**:它是和 GRAB_TURN_MS 配成一对标定出来的
// ——"3 次 × 250ms"对应爪子偏心需要补的那个角度。只加速度不改时长,转过的角度按比例
// 变大,球就被顶到爪子旁边而不是正前方了。要提速得两个一起按同比例改。
pub(crate) const GRAB_TURN_SPEED: i32 = 18;
// 太近(≥ GRAB_AREA_MAX)时的后退速度。快一点只是退得更远些,退多了下一轮自己会再靠上来。
pub(crate) const BACKWARD_SPEED: i32 = 24;

// ── 第12次修改:让"发出的小指令"真的能变成运动 ─────────────────────────────
// 这台底盘有静摩擦死区:低于起动门限(直行 ≈ 21% PWM、原地转 ≈ 27% PWM,随电池/地面漂移)
// 的指令产生的位移恰好为零。对这样的执行器,有效的控制原语只有一种:
// **幅值恒定在门限之上、用时长决定运动量**。下面几个常量都服从这条原则。
//
// 大方位角先原地对准(px,640 宽基准):行驶中的差速修正幅值只有十来个 cmd,追不上大
// 方位角 —— 实测偏差 -240px 时车一路直冲到球侧旁 14cm 处才停下,随后原地死锁。
pub(crate) const PIVOT_OFFSET_PX: i32 = 140;
// 原地转卡死自救的加成上限(cmd):脉冲发了、车没动(偏差没变),就逐脉冲 +2,一直加到车动。
pub(crate) const PIVOT_STALL_BOOST_MAX: i32 = 12;
// 一个原地转脉冲前后,偏差至少变化这么多像素才算"转起来了"。
const PIVOT_PROGRESS_PX: i32 = 12;
// 近距无进展看门狗:z 低于此值、且距离和偏差连续超时都没改善 → 后退重追。
// 任何基于模型的静摩擦补偿都可能在新地面/低电量下失效,这条是兜底。
pub(crate) const STUCK_WATCH_Z_M: f32 = 0.30;
pub(crate) const STUCK_TIMEOUT_MS: u64 = 5000;
pub(crate) const STUCK_BACKOFF_MS: u64 = 300;
const STUCK_PROGRESS_Z_M: f32 = 0.008;
const STUCK_PROGRESS_PX: i32 = 30;
// 触发抓取允许的最大车速(m/s):车还在滑行就不下爪 —— 滑行会再滑进 1~4cm,落到"太近"一侧
// (实测面积 ≥0.52 触发的 4 次全部空抓,0.42~0.46 触发的 7 次抓住 5 次)。
pub(crate) const GRAB_FIRE_MAX_SPEED: f32 = 0.04;
// 对准列偏移(px,640 宽基准):爪子轴线若相对相机轴线有装配偏心,把球对到爪子那一列。
pub(crate) const GRAB_AIM_OFFSET_PX: i32 = 0;
// 下爪瞬间允许的最大横向摆动(px/帧,640 宽基准):原地转的余转还在带着球扫过画面时不下爪。
// 11cm 处约 45px/cm:18px/帧 ≈ 车头 0.35rad/s,闭合 0.2s 里爪子横扫不到 8mm;YOLO 框心跳 ±8px 以内。
pub(crate) const GRAB_FIRE_MAX_SWING_PX: i32 = 18;

// ── 第13次修改:停得准、找得到、对正再贴桶(12-19 下午 6 分钟实测)────────────
// 门控改看"预测滑停点"(见 `grab_hold`):按现在的速度再滑 v·τ + v²/2a 之后会停在的面积比。
// 实测直接抓落在 0.41~0.51 的 11 次抓住 9 次,后退后落在 0.375/0.407 的两次全部空抓(太远),
// ≥0.52 太近 —— 可用窗口只有约 1.3cm 宽,所以停车点取窗口中段,而不是贴着一边。
pub(crate) const GRAB_STOP_AREA: f32 = 0.44;
// 进入抓球线后至少等这么久(车真正停住、面积收敛)再决定抓还是退。
pub(crate) const GRAB_SETTLE_MS: u64 = 300;
// 门控的预测滑停只在车速不超过它时使用(m/s):再快就交给纵向闭环的滑停预测去收油。
const GATE_LEAD_MAX_SPEED: f32 = 0.08;
// 预测滑行距离的自适应缩放范围:停短了 ×0.5、停进"太近" ×1.5。实际滑行随帧率/电量/地面变
// (调试模式 5~8fps 一帧就 0.15~0.2s,比赛模式帧率高一倍),靠这一档在两次停车内自己找平。
const LEAD_SCALE_MIN: f32 = 0.25;
const LEAD_SCALE_MAX: f32 = 2.0;

// ── 第14次修改(12-19 晚 3×6 分钟逐帧日志):停车先于日志、按真实速度预测滑停、后退改成小步闭环 ──
// 近距爬行是"粘-滑":打滑瞬间实测 5~7cm/s,α-β 观测器只报 2~3cm/s,按它预测的滑行短了一半以上
// (太近 51 次/3 轮)。预测滑停点改取"观测器速度"与"最近 SPEED_RECENT_TTL_MS 内两帧斜率的最大值"的
// 大者。斜率封顶在 GATE_LEAD_MAX_SPEED,提前量最多 3.3cm,只会让门控在停车线前 3cm 内进线。
const SPEED_RECENT_TTL_MS: u64 = 300;
// 后退脉冲后的静止观测:刹车滞后约 0.27s,固定窗到期时车往往还在倒滑(实测面积 0.505→0.422→0.380
// 仍在掉),此刻复判要么带着滚动下爪(后退后直接抓 11 次只中 1 次),要么误判退过头。改成读数连续
// `BACKOFF_STABLE_FRAMES` 帧稳定才算停稳,最短 BACKOFF_SETTLE_MS、最长 BACKOFF_SETTLE_MAX_MS。
const BACKOFF_SETTLE_MAX_MS: u64 = 900;
const BACKOFF_STABLE_AREA: f32 = 0.015;
const BACKOFF_STABLE_FRAMES: u8 = 2;
// 还没退够时下一发后退脉冲的加长倍数与上限(ms):第一发只有配置的 `grab_backoff_ms`,停稳后读数说话,
// 没退够再逐发加长 —— 退多少由读数闭环决定,不靠一次盲退(100ms 一发实测退 2~4cm,几乎必然出带)。
const BACKOFF_ESCALATE: f32 = 1.6;
const BACKOFF_MAX_MS: u64 = 200;
// ── 抓球前的对齐要准(12-19 晚 36 次直接下爪逐帧回放)──
// "对不准"的来源不是居中门限本身,而是近距原地转脉冲的通电时间:它由逐帧相位推进,指令被 ESP32
// 保持到下一帧才换 —— 名义 45ms,实际通电一整个帧周期(调试模式 55~180ms,日志落盘那帧最长)。
// 一发让球心在画面里走 60~350px(约 10°~30°),而它要修的偏差往往只有 25~55px:必然过冲到另一侧
// 40~70px;进线之后只要还在居中门限(贴到球跟前约 ±92px)外就照旧连发、不等余转停,球一扫进门限、
// 停稳 300ms 就下爪。最终偏差 ≥36px 的 9 次空抓 7 次,<36px 的 27 次只空抓 5 次。
// 两处改动:
//  (1) 近距原地转脉冲按墙钟定时(`servo_step_with_lon`):时长与偏差成正比,夹在 near_pulse_min/max_ms;
//  (2) 停稳后偏差还大就先不下爪,单发小转、等停稳再量(`fine_aim_step`)。
const AIM_TIGHT_PX: i32 = 40;
// 最多发几发、从第一次"可以下爪"起最多花多久;用完还偏就照旧下爪(总比不抓强)。
const AIM_MAX_PULSES: u8 = 3;
const AIM_TIMEOUT_MS: u64 = 2500;
// "车头已停住":最近两帧偏差与这一帧相差都不超过它。脉冲之后的余转还在带球走时量的不算。
const AIM_STABLE_PX: i32 = 6;
// 上一发没让偏差变化超过 AIM_STALL_PX → 静摩擦没破,转速加一档;转起来了就撤两档。总加成封顶在
// 原地转的卡死上限(`pivot_stall_boost_max`)。
const AIM_STALL_PX: i32 = 8;
const AIM_STALL_STEP: i32 = 4;
// 通电时长按"球心每 ms 走多少像素"反推:初值取实测(一帧 55~60ms 约 95px),之后按上一发实测增益的
// 均值修正;指令到轮子有约 AIM_LATENCY_MS 的延迟,算时长时先扣掉。只转剩余偏差的 90%。
const AIM_GAIN_PX_PER_MS: f32 = 2.0;
const AIM_LATENCY_MS: f32 = 10.0;
const AIM_MIN_MS: u64 = 20;
const AIM_MAX_MS: u64 = 60;
// 近距目标连续性:上一帧面积比 ≥ 此值(约 0.2m 内)、这一帧骤降到它的 1/4 以下,只可能是
// 近球漏检时 `best_ball` 切到了远处的小球(12-19 上午逐帧日志:0.40→0.03,观测器以为球退到
// 0.4m 外,车以满档冲顶近球)。这种帧按近球漏检处理:宽限期内硬停等它重现。
const TRACK_SWITCH_MIN_AREA: f32 = 0.12;
const TRACK_SWITCH_DROP_FRAC: f32 = 0.25;
// 定点扫描搜索("转一拍、停一拍"),找球与找桶共用。连续原地旋转时远处的桶/球淹没在运动
// 模糊里,车一停识别就正常(实测:离桶 1.2m 连转 5 圈没有一次检出;7 次找球共 71s)。
// 每拍原地转的时长按墙钟计(与帧率无关),拍间停稳至少这么久且不少于两帧。
pub(crate) const SCAN_SPIN_MS: u64 = 300;
pub(crate) const SCAN_DWELL_MS: u64 = 280;
pub(crate) const SCAN_SPEED: i32 = 32;
// 转一圈的拍数。实测(12-19 五次运行 44 次找桶):300ms 一拍约 27°(四分位 22~31°);对正脉冲 220ms 转
// 17.4°、161ms 转 11.1°,即死区约 57ms、之后约 107°/s,同一量级。方向记忆按它折算每拍转角,
// 见 `ReturnMemory`;满一圈挪车也按它数。
pub(crate) const SCAN_STEPS_PER_TURN: i32 = 13;
// 找球每满一圈没见球挪一次车:第一次倒一下(把车头正下方盲区里的球露出来),之后每次前进一段,
// 越找不到走得越远(每多一轮 +600ms,封顶 3s)。
const SCAN_REVERSE_MS: u64 = 500;
const SCAN_ADVANCE_MS: u64 = 1200;
const SCAN_ADVANCE_STEP_MS: u64 = 600;
const SCAN_ADVANCE_MAX_MS: u64 = 3000;
// 第15次修改:"回到来时的桶"(见 `ReturnMemory`)。投完桶倒退停住时桶在车尾后约这么远(只影响
// 视差项);按面积估的球距封顶;车停在球前约 0.11m;找球挪车的速度粗估。
const RETURN_BUCKET_BEHIND_M: f32 = 0.4;
const RETURN_BALL_STOP_M: f32 = 0.11;
const RETURN_BALL_MAX_RANGE_M: f32 = 1.5;
const RETURN_MOVE_SPEED_MPS: f32 = 0.25;
// 相机焦距(像素):640 宽画面水平视场约 61°。
const RETURN_CAM_FOCAL_PX: f32 = 540.0;
// 找桶起手不停看连续转的时长 = (目标方位 − 留的角度) / 转速,封顶。转速取对正脉冲的实测
// (死区约 57ms,之后约 107~130°/s);留的角度保证连续转加上刹车余转也不会把桶转出画面,
// 剩下的交给逐拍扫(一拍约 27°,一两拍就到)。宁可少转:转过头要绕近一整圈。
const RETURN_CONT_DEG_PER_S: f32 = 120.0;
pub(crate) const RETURN_JUMP_LEAD_DEG: f32 = 40.0;
const RETURN_JUMP_MAX_MS: u64 = 1200;
// 找球挪过车、或找球扫了很多拍(里程和每拍转角都只有粗估)时,掉头幅度收着点。
const RETURN_JUMP_LEAD_UNCERTAIN_DEG: f32 = 70.0;
const RETURN_JUMP_MAX_UNCERTAIN_MS: u64 = 800;
const RETURN_UNCERTAIN_SPINS: u16 = 5;
// 黑匣子日志两次全盘 sync 的最小间隔(ms)。StarryOS 上一次全盘 sync 实测 80~110ms,
// 状态每变一次就 sync 一次会把控制帧从 55ms 拖到 190ms,调试模式下转向脉冲被拉长 3 倍。
// `AKARS_LOG_SYNC_MS` 可覆盖(0 = 每条都 sync,旧行为)。
const LOG_SYNC_MIN_MS: u64 = 1000;

pub fn install_signal_handlers() {
    unsafe {
        crate::linux::signal(crate::linux::SIGINT, signal_handler);
        crate::linux::signal(crate::linux::SIGTERM, signal_handler);
    }
}

extern "C" fn signal_handler(_: i32) {
    STOP_REQUESTED.store(true, Ordering::SeqCst);
}

pub fn stop_requested() -> bool {
    STOP_REQUESTED.load(Ordering::SeqCst)
}

pub fn run_tennis_hunter(
    camera: UsbCamera,
    model: YoloModel,
    motor: Motor,
    arm: Arm,
    config: RobotConfig,
) {
    run_tennis_hunter_with_boot_pulses(camera, model, motor, arm, config, None);
}

pub fn run_tennis_hunter_with_boot_pulses(
    mut camera: UsbCamera,
    mut model: YoloModel,
    mut motor: Motor,
    mut arm: Arm,
    config: RobotConfig,
    pre_read_boot_pulses: Option<(Option<i32>, Option<i32>, Option<i32>)>,
) {
    let mut robot = RobotState::default();
    // 上一帧看到的居中偏差(像素)。预测刹车要用"两帧之间偏差缩了多少"当作一帧转动的
    // 行程量,所以它必须逐帧穿过主循环;上一帧没看到球时是 None,刹车自动让位给纯比例。
    let mut prev_offset: Option<i32> = None;
    let mut total_time = Duration::ZERO;
    let mut frame_count = 0u64;
    let mut frame_idx = 0u64;
    let mut first_ball_logged = false;
    let cam_info = camera.info();
    let (model_w, model_h) = model.input_dimensions();
    let input_format = model.input_format();
    let input_len = input_format.buffer_len(model_w, model_h).unwrap_or(0);
    if input_len == 0 {
        eprintln!("[camera] invalid model input size: {}x{}", model_w, model_h);
        motor.standby();
        return;
    }
    eprintln!("[tpu] model input format: {input_format:?}");
    boot_stage_log(
        "hunter_enter",
        &format!(
            "frame={}x{} model={}x{} fmt={:?}",
            cam_info.width, cam_info.height, model_w, model_h, input_format
        ),
    );
    {
        let cfg = config::get();
        blackbox_log(&format!(
            "=== boot frame={}x{} model={}x{} fmt={:?} grab={:.2}/{:.2} vmax={:.2} decel={:.2} lag={:.2} kp_v={:.1} kff_v={:.1} kp_x={:.3} kd_x={:.3} scale={} min={} ===",
            cam_info.width,
            cam_info.height,
            model_w,
            model_h,
            input_format,
            cfg.grab.grab_area,
            cfg.grab.grab_area_max,
            cfg.chassis.chase_v_max,
            cfg.chassis.chase_brake_decel,
            cfg.chassis.chase_brake_lag_s,
            cfg.chassis.chase_kp_v,
            cfg.chassis.chase_kff_v,
            cfg.chassis.lane_break_px,
            cfg.chassis.turn_pulse_speed,
            cfg.motor.speed_scale,
            cfg.motor.min_speed,
        ));
    }
    let mut input_buffer = vec![0u8; input_len];

    if let Some(boot_pulses) = pre_read_boot_pulses {
        blackbox_log(&format!(
            "[arm] boot_pos p0={:?} p1={:?} p2={:?} (pre-init)",
            boot_pulses.0, boot_pulses.1, boot_pulses.2
        ));
    } else {
        let t_arm = Instant::now();
        arm.grab_pos();
        let boot_pulses = arm.read_all_pulses();
        boot_stage_log(
            "arm_ready",
            &format!(
                "grab_pos+read_all_pulses p0={:?} p1={:?} p2={:?} ({:.1}ms)",
                boot_pulses.0,
                boot_pulses.1,
                boot_pulses.2,
                t_arm.elapsed().as_secs_f64() * 1000.0
            ),
        );
        blackbox_log(&format!(
            "[arm] boot_pos p0={:?} p1={:?} p2={:?}",
            boot_pulses.0, boot_pulses.1, boot_pulses.2
        ));
    }

    // 一直跑到收到 SIGINT/SIGTERM 为止:调用方传入的帧数上限不再生效。
    while !stop_requested() {
        frame_idx += 1;

        // ── 桶流程进行中:独占一帧跑桶色检测(不推理),由 robot.bucket.is_active() 触发。
        if robot.bucket.is_active() {
            let bucket_start = Instant::now();
            let frame = match camera.get_frame() {
                Ok(frame) => frame,
                Err(err) => {
                    eprintln!("[bucket] frame failed: {err}");
                    sleep_us(100_000);
                    continue;
                }
            };
            let capture_us = bucket_start.elapsed().as_micros() as i64;
            let control_start = Instant::now();
            let outcome = robot.bucket.step(
                bucket::FrameView {
                    pixels: &frame.pixels,
                    width: frame.width as i32,
                    height: frame.height as i32,
                    planar: crate::camera::PlanarFormat::I422,
                },
                &mut motor,
                &mut arm,
                Instant::now(),
            );
            let control_time = control_start.elapsed();
            eprintln!(
                "[time] frame={} capture={:.1} ms [bucket]",
                frame_idx,
                capture_us as f32 / 1000.0
            );
            let frame_time = Duration::from_micros(capture_us.max(0) as u64) + control_time;
            total_time += frame_time;
            frame_count += 1;
            let fps = if frame_time.as_secs_f32() > 0.0 {
                1.0 / frame_time.as_secs_f32()
            } else {
                0.0
            };
            let avg_fps = if total_time.as_secs_f32() > 0.0 {
                frame_count as f32 / total_time.as_secs_f32()
            } else {
                0.0
            };
            eprintln!(
                "[FPS] {fps:.2} avg: {avg_fps:.2} ({:.1}ms, control={:.1}ms)",
                frame_time.as_secs_f32() * 1000.0,
                control_time.as_secs_f32() * 1000.0
            );

            if outcome == BucketOutcome::Finished {
                prev_offset = None;
                robot.status = RobotStatus::ChaseTennis;
                robot.miss_count = 0;
                robot.gate.reset();
                robot.chase.reset();
                // 投完桶倒退停住,车头背着桶:方向记忆从这里重新起算(出发系原点 = 现在的车位姿)。
                robot.scan.stop();
                robot.scan.dir = 0;
                robot.ret.at_bucket(RETURN_BUCKET_BEHIND_M);
                robot.track_area = 0.0;
                robot.switch_frames = 0;
                robot.hold_since = None;
                robot.v_stop = None;
                robot.last_frame_at = None;
                robot.prev_engaged = false;
                robot.prev_steer_phase = 0;
                robot.prev_hard_stop = false;
                robot.turn_stall_frames = 0;
                robot.smooth_turn = 0.0;
                robot.search_ramp = 0;
                robot.steer_phase = SteerPhase::Straight;
                robot.ball_cx = 0;
                robot.area_ratio = 0.0;
            }
            continue;
        }

        // ── 取帧:内核 ioctl 4 返回 YUV422 planar(I422),用户态转换后喂张量。
        let capture_start = Instant::now();
        let frame = match camera.get_frame() {
            Ok(frame) => frame,
            Err(err) => {
                eprintln!("[camera] failed to get frame: {err}");
                sleep_us(100_000);
                continue;
            }
        };
        let capture_us = capture_start.elapsed().as_micros() as i64;
        if frame_idx == 1 {
            boot_stage_log(
                "first_frame",
                &format!(
                    "capture={:.1}ms {}x{}",
                    capture_us as f32 / 1000.0,
                    frame.width,
                    frame.height
                ),
            );
        }

        let preprocess_start = Instant::now();
        let preprocess_result = match input_format {
            ModelInputFormat::RgbPlanar => image_bridge::yuv422p_to_rgb_planar(
                &frame.pixels,
                &mut input_buffer,
                model_w,
                model_h,
            ),
            ModelInputFormat::Yuv420Planar => image_bridge::yuv422p_to_yuv420p_scaled(
                &frame.pixels,
                &mut input_buffer,
                frame.width as i32,
                frame.height as i32,
                model_w,
                model_h,
            ),
            ModelInputFormat::YuvNv12 => {
                image_bridge::yuv422p_to_nv12(&frame.pixels, &mut input_buffer, model_w, model_h)
            }
            ModelInputFormat::YuvNv21 => {
                image_bridge::yuv422p_to_nv21(&frame.pixels, &mut input_buffer, model_w, model_h)
            }
        };
        if let Err(err) = preprocess_result {
            eprintln!("[pre] YUV preprocess failed: {err}");
            continue;
        }
        let preprocess_us = preprocess_start.elapsed().as_micros() as i64;

        let image_w = frame.width as i32;
        let image_h = frame.height as i32;
        let mut timing = InferTiming::default();
        let inference_result = match input_format {
            ModelInputFormat::RgbPlanar => model.infer_rgb_planar_timed(
                &input_buffer,
                image_w,
                image_h,
                config.inference,
                Some(&mut timing),
            ),
            ModelInputFormat::Yuv420Planar
            | ModelInputFormat::YuvNv12
            | ModelInputFormat::YuvNv21 => model.infer_yuv420_timed(
                &input_buffer,
                image_w,
                image_h,
                config.inference,
                Some(&mut timing),
            ),
        };

        let detections = match inference_result {
            Ok(detections) => detections,
            Err(err) => {
                eprintln!("[detect] inference failed: {err}");
                continue;
            }
        };

        eprintln!(
            "[time] frame={} capture={:.1} pre={:.1} fwd={:.1} post={:.1} ms",
            frame_idx,
            capture_us as f32 / 1000.0,
            preprocess_us as f32 / 1000.0,
            timing.forward_us as f32 / 1000.0,
            timing.postprocess_us as f32 / 1000.0,
        );

        let control_start = Instant::now();
        prev_offset = handle_detections(
            &detections,
            image_w,
            image_h,
            prev_offset,
            &mut robot,
            &mut motor,
            &mut arm,
        );

        let control_time = control_start.elapsed();
        if frame_idx == 1 {
            boot_stage_log(
                "first_infer",
                &format!(
                    "pre={:.1}ms fwd={:.1}ms post={:.1}ms ctrl={:.1}ms dets={}",
                    preprocess_us as f32 / 1000.0,
                    timing.forward_us as f32 / 1000.0,
                    timing.postprocess_us as f32 / 1000.0,
                    control_time.as_secs_f64() * 1000.0,
                    detections.len(),
                ),
            );
            blackbox_log(&format!(
                "[boot] first_frame_infer total_ms={} capture={:.1}ms pre={:.1}ms fwd={:.1}ms post={:.1}ms ctrl={:.1}ms dets={}",
                boot_elapsed_ms(),
                capture_us as f32 / 1000.0,
                preprocess_us as f32 / 1000.0,
                timing.forward_us as f32 / 1000.0,
                timing.postprocess_us as f32 / 1000.0,
                control_time.as_secs_f64() * 1000.0,
                detections.len(),
            ));
        }
        if !first_ball_logged && !detections.is_empty() {
            first_ball_logged = true;
            boot_stage_log(
                "first_ball_seen",
                &format!("frame={frame_idx} dets={}", detections.len()),
            );
            blackbox_log(&format!(
                "[boot] first_ball_seen total_ms={} frame={frame_idx} dets={}",
                boot_elapsed_ms(),
                detections.len()
            ));
        }
        let frame_time = Duration::from_micros(
            capture_us.max(0) as u64
                + preprocess_us.max(0) as u64
                + timing.forward_us.max(0) as u64
                + timing.postprocess_us.max(0) as u64,
        ) + control_time;
        total_time += frame_time;
        frame_count += 1;
        let fps = if frame_time.as_secs_f32() > 0.0 {
            1.0 / frame_time.as_secs_f32()
        } else {
            0.0
        };
        let avg_fps = if total_time.as_secs_f32() > 0.0 {
            frame_count as f32 / total_time.as_secs_f32()
        } else {
            0.0
        };
        eprintln!(
            "[FPS] {fps:.2} avg: {avg_fps:.2} ({:.1}ms, control={:.1}ms)",
            frame_time.as_secs_f32() * 1000.0,
            control_time.as_secs_f32() * 1000.0
        );
    }

    motor.standby();
    preserve_frame_log();
}

/// 逐帧日志(stderr)在内存盘 /run 上,一断电就没了 —— 12-19 下午那轮的逐帧日志因此没留下来,
/// 停车滑行、目标切换这些只能靠黑匣子反推。调试模式(`AKARS_FILE_LOG` 指向文件)收到退出信号、
/// 电机复位之后,把它拷到 SD 再走;比赛模式(`off`/未设)不写 SD。
fn preserve_frame_log() {
    const SRC: &str = "/run/akars.log";
    const DST_DIR: &str = "/root";
    let Ok(file_log) = std::env::var("AKARS_FILE_LOG") else {
        return;
    };
    if file_log.is_empty() || file_log == "off" {
        return;
    }
    match copy_file_synced(SRC, DST_DIR) {
        Ok(n) => eprintln!("[log] frame log preserved: {n} bytes -> {DST_DIR}/akars.log"),
        Err(err) => eprintln!("[log] frame log NOT preserved: {err}"),
    }
}

/// 把 `src` 整个拷成 `dst_dir`/akars.log 并全盘同步。返回拷贝的字节数。
fn copy_file_synced(src: &str, dst_dir: &str) -> std::io::Result<u64> {
    let dst = std::path::Path::new(dst_dir).join("akars.log");
    std::fs::copy(src, &dst)?;
    std::fs::File::open(&dst)?.sync_all()?;
    crate::linux::sync_all();
    Ok(std::fs::metadata(&dst)?.len())
}

/// 取 bbox 面积最大的检测当目标球(NMS 后通常只有一个,留多候选容错)。
fn best_ball(detections: &[Detection]) -> Option<&Detection> {
    detections.iter().max_by(|a, b| {
        let area_a = a.bbox.w * a.bbox.h;
        let area_b = b.bbox.w * b.bbox.h;
        area_a.total_cmp(&area_b)
    })
}

/// 球框面积 / 画面面积。尺度无关的距离代理(真实距离 ∝ 1/√area)。
fn ball_area_ratio(best: &Detection, image_w: i32, image_h: i32) -> f32 {
    let image_area = (image_w.max(1) * image_h.max(1)) as f32;
    (best.bbox.w * best.bbox.h) / image_area
}

/// 球框底边是否已贴出画面底边(球出镜头)。触球近距离下框底碰到画面边缘,
/// 面积被裁剪后不再满足 1/z²,距离读数失真且只能单调偏大,是"贴脸"的硬信号。
/// 两路信号取并:①框底贴到画面底边余量线;②框被削矮(w−h 超过长宽差阈值,
/// 球是刚体球、正常成像 w≈h,只有底部出画才会拉开这个差)。
fn ball_bottom_clipped(best: &Detection, image_h: i32) -> bool {
    let y2 = best.bbox.y + best.bbox.h / 2.0;
    let touches_bottom = y2 >= image_h as f32 - BOTTOM_CLIP_PX;
    let aspect_squashed = best.bbox.w - best.bbox.h > BOTTOM_CLIP_ASPECT_PX;
    touches_bottom || aspect_squashed
}

/// 近距目标连续性:上一帧面积比 ≥ 约 0.2m 内、这一帧骤降到它的 1/4 以下 —— 等效距离一帧之内
/// 翻倍,只可能是近球漏检、`best_ball` 切到了远处的小球(见 `TRACK_SWITCH_*`)。
/// 记录"真实"接近速度:两帧斜率法的最大值,保留 `SPEED_RECENT_TTL_MS`(第14次修改)。
///
/// 近距爬行是粘-滑:车停几帧、然后一下滑到 5~7cm/s。α-β 观测器的速度读数被滤波拉平,进线那一刻
/// 只报 2~3cm/s(12-19 晚逐帧日志:太近的 51 次里观测器速度中位数 0.03,两帧斜率 0.05~0.08),
/// 按它预测的滑行短了一半。斜率只取正向(逼近),后向(车在后退/读数回升)不拖低预测。
pub(crate) fn track_real_speed(
    robot: &mut RobotState,
    obs: &crate::chase::ChaseObservation,
    now: Instant,
) {
    if let Some(t) = robot.speed_recent_at {
        if now.duration_since(t) > Duration::from_millis(SPEED_RECENT_TTL_MS) {
            robot.speed_recent = 0.0;
            robot.speed_recent_at = None;
        }
    }
    if let Some((t2, z2)) = robot.z_prev2 {
        let span = now.duration_since(t2).as_secs_f32();
        if (0.08..=0.30).contains(&span) {
            let slope = ((z2 - obs.z_hat) / span).clamp(0.0, GATE_LEAD_MAX_SPEED);
            if slope > robot.speed_recent {
                robot.speed_recent = slope;
                robot.speed_recent_at = Some(now);
            }
        }
    }
    robot.z_prev2 = robot.z_prev;
    robot.z_prev = Some((now, obs.z_hat));
}

fn is_target_switch(prev_area: f32, new_area: f32) -> bool {
    prev_area >= TRACK_SWITCH_MIN_AREA && new_area < prev_area * TRACK_SWITCH_DROP_FRAC
}

/// 处理一帧检测,返回这一帧的居中偏差(没看到球时 None)。
///
/// 追球主控采用 `ChaseController`（α-β 状态观测器 + 纵向平方根制动 PD + 横向微分阻尼 PD）：
/// - 1~3 帧短漏检用观测器预测保持，绝不清空 `GrabGate` 引发重加速顶球；
/// - 纵向根据等效距离 `z_hat` 与接近速度 `v_hat` 实时计算平方根制动曲线与预测滑停点，
///   到位前提前收油并用 `motor.hard_stop()`（STOP+BRAKE 双保险）刹停；
/// - 横向用施密特死区 + 连续 PD 微分阻尼平滑差速，消除近距硬跳变。
fn handle_detections(
    detections: &[Detection],
    image_w: i32,
    image_h: i32,
    prev_offset: Option<i32>,
    robot: &mut RobotState,
    motor: &mut Motor,
    arm: &mut Arm,
) -> Option<i32> {
    let cfg = config::get();
    let now = Instant::now();
    let dt = robot
        .last_frame_at
        .map(|prev| now.duration_since(prev).as_secs_f32())
        .unwrap_or(0.055)
        .clamp(0.02, 0.25);
    robot.last_frame_at = Some(now);

    // 抓取序列进行中:主循环照常取帧/推理/打日志,这里只按时间戳推进各阶段;
    // 但每帧仍观测面积 —— Backoff 到期的闭环复判要用(只测量,不转向)。
    if !matches!(robot.grab_phase, GrabPhase::Idle) {
        if let Some(b) = best_ball(detections) {
            robot.ball_clipped = ball_bottom_clipped(b, image_h);
            let raw = ball_area_ratio(b, image_w, image_h);
            robot.gate.observe(raw, &cfg);
            // 第14次修改:逐帧留原始读数(后退后"停稳"判定用)和球心是否还在对准列上。
            robot.backoff_raw_prev = robot.backoff_raw;
            robot.backoff_raw = Some(raw);
            let off = b.bbox.x as i32 - aim_center(image_w, &cfg);
            robot.backoff_offcentre =
                off.abs() > proximity_center_margin_in(image_w, robot.gate.ema, &cfg.chassis);
            if servo_log() {
                eprintln!(
                    "[grab] observe phase={:?} raw={:.3} ema={:.3} clipped={}",
                    robot.grab_phase, raw, robot.gate.ema, robot.ball_clipped
                );
            }
        } else {
            robot.ball_clipped = false;
            robot.backoff_raw_prev = robot.backoff_raw;
            robot.backoff_raw = None;
        }
        advance_grab(robot, motor, arm, bucket_enabled());
        return None;
    }

    let polarity = if cfg.chassis.turn_reverse { -1 } else { 1 };

    // 近距目标连续性:近球偶尔漏检一两帧时,`best_ball` 会切到视野里远处的小球,等效距离一帧
    // 之内从 0.11m 跳到 0.37m。观测器信了它就会重新加速冲顶近球(12-19 上午逐帧日志实测)。
    // 这样的帧当作近球漏检处理;连续超过宽限帧数才承认近球真丢了。
    let seen = best_ball(detections);
    let switched = seen.is_some_and(|b| {
        is_target_switch(robot.track_area, ball_area_ratio(b, image_w, image_h))
    });
    robot.switch_frames = if switched { robot.switch_frames + 1 } else { 0 };
    let best = if switched && robot.switch_frames <= cfg.grab.lost_grace_frames {
        None
    } else {
        seen
    };

    let Some(best) = best else {
        robot.miss_count += 1;

        // 1~3 帧短漏检且观测器已锁定：用 α-β 观测器预测保持，绝不清空 GrabGate，
        // 且只维持直行或停稳、不盲打转向，彻底消除漏检 1 帧引发状态复位 + 猛冲/甩弯。
        if robot.miss_count <= SHORT_MISS_HOLD_FRAMES && robot.chase.is_initialized() {
            if let Some(obs) = robot.chase.predict_miss(dt, &cfg) {
                robot.gate.ema = obs.area_ema;
                // 近距（z < 0.24m）短漏检时立即硬停等球重现，绝不在球跟前盲冲顶球；
                // 远处保持平滑直行，且两者都不清空 GrabGate / 观测器状态。
                if obs.z_hat < 0.24 {
                    motor.hard_stop();
                } else {
                    let lon = robot.chase.step_longitudinal(
                        &obs,
                        robot.gate.engaged,
                        matches!(robot.steer_phase, SteerPhase::Straight),
                        &cfg,
                    );
                    if lon.hard_stop {
                        motor.hard_stop();
                    } else {
                        motor.drive(lon.forward_cmd, lon.forward_cmd);
                    }
                }
                if robot.miss_count == 1 {
                    blackbox_log(&format!(
                        "[miss] hold pred_z={:.3}m v={:.2} near_stop={}",
                        obs.z_hat,
                        obs.closing_speed,
                        obs.z_hat < 0.20
                    ));
                }
                return None;
            }
        }

        robot.chase.reset();
        robot.steer_phase = SteerPhase::Straight;
        robot.prev_engaged = false;
        robot.prev_steer_phase = 0;
        robot.prev_hard_stop = false;
        robot.turn_stall_frames = 0;
        robot.smooth_turn = 0.0;

        if robot.miss_count <= cfg.grab.lost_grace_frames {
            robot.search_ramp = 0;
            // 宽限期内:刚才还看得到球,先双保险停住等它重现,别急着盲搜;
            // 若已经进入 engaged（球就在爪子跟前因贴近裁切偶发漏检），保留 gate 状态与驻留计时，
            // 避免球重现后重新计时导致犹豫不下爪。
            eprintln!(
                "[detect] missed {}/{} frames, holding",
                robot.miss_count, cfg.grab.lost_grace_frames
            );
            motor.hard_stop();
            if robot.miss_count == SHORT_MISS_HOLD_FRAMES + 1 {
                blackbox_log(&format!(
                    "[detect] lost hold grace ({}/{}) engaged={}",
                    robot.miss_count, cfg.grab.lost_grace_frames, robot.gate.engaged
                ));
            }
        } else {
            // 真丢了才复位门控,定点扫描("转一拍、停一拍",见 `ScanSearch`):连续旋转时远处的球
            // 淹没在运动模糊里,车停住的那两帧才看得到。起扫方向朝球最后出现的一侧。
            robot.gate.reset();
            robot.status = RobotStatus::ChaseTennis;
            robot.track_area = 0.0;
            robot.switch_frames = 0;
            robot.hold_since = None;
            let last_offset = robot.ball_cx - image_w / 2;
            // 起扫方向朝球最后出现的一侧。
            robot.scan.dir = if last_offset >= 0 { -1 } else { 1 };
            if robot.miss_count == cfg.grab.lost_grace_frames + 1 {
                // 宽限期内车一直刹着,已经是停稳的:停稳"至少两帧"这一条就保证了先看清眼前。
                robot.scan.look_first(0);
                let side = if robot.scan.dir >= 0 { "left" } else { "right" };
                eprintln!("[detect] ball lost, scanning {side} (last seen {side})");
                blackbox_log(&format!(
                    "[detect] ball lost -> scan {} (last_cx={})",
                    side, robot.ball_cx
                ));
            }
            // 每满一圈没见球挪一次车:第一次倒一下(把车头正下方盲区里的球露出来),之后前进一段。
            let s = cfg.chassis.scan_speed.max(20) * polarity;
            let back = -cfg.chassis.backward_speed.max(20);
            let fwd = cfg.chassis.scan_speed.max(20);
            let per_turn = cfg.chassis.scan_steps_per_turn.max(2) as u16;
            let (spins_before, moves_before) = (robot.scan.spins(), robot.scan.moves);
            robot.scan.step(motor, now, &cfg, (-s, s), per_turn, |m, n| {
                let (wheels, ms, what) = if n == 1 {
                    (back, SCAN_REVERSE_MS, "reverse")
                } else {
                    // 越找不到走得越远:远处的球要靠近了才看得见。
                    let ms = (SCAN_ADVANCE_MS + SCAN_ADVANCE_STEP_MS * u64::from(n - 2))
                        .min(SCAN_ADVANCE_MAX_MS);
                    (fwd, ms, "advance")
                };
                blackbox_log(&format!(
                    "[scan] ball not seen after a full turn -> {what} {ms}ms (#{n})"
                ));
                drive_for(m, wheels, wheels, ms);
            });
            // 方向记忆:这一帧发了一拍,车头方向就变了 360/每圈拍数 度;挪了车按指令时长粗估里程。
            if robot.scan.spins() != spins_before {
                robot
                    .ret
                    .turned(robot.scan.dir, 360.0 / per_turn as f32);
            }
            if robot.scan.moves != moves_before {
                let ms = if robot.scan.moves == 1 {
                    -(SCAN_REVERSE_MS as f32)
                } else {
                    (SCAN_ADVANCE_MS + SCAN_ADVANCE_STEP_MS * u64::from(robot.scan.moves - 2))
                        .min(SCAN_ADVANCE_MAX_MS) as f32
                };
                robot.ret.travelled(ms / 1000.0 * RETURN_MOVE_SPEED_MPS);
            }
        }
        return None;
    };
    robot.miss_count = 0;
    robot.search_ramp = 0;
    robot.scan.stop();
    robot.switch_frames = 0;

    let area_ratio = ball_area_ratio(best, image_w, image_h);
    robot.track_area = area_ratio;
    let ball_cx = best.bbox.x as i32;
    // 方向记忆:自上次累计运动以来第一次看到球,记下此刻车的位姿和球的方位、距离。
    if robot.ret.awaiting_ball() {
        let range = (cfg.chassis.chase_dist_scale.max(0.01) / area_ratio.max(1e-4).sqrt())
            .clamp(0.15, RETURN_BALL_MAX_RANGE_M);
        let (beta, range) = ball_sighting(ball_cx, image_w, range);
        robot.ret.sees_ball(beta, range);
    }

    // α-β 纵向观测器产出平滑物理距离 z_hat、接近速度 closing_speed 与滤波面积 area_ema。
    let obs = robot.chase.observe(area_ratio, dt, &cfg);
    track_real_speed(robot, &obs, now);
    // "够近且居中"的驻留判定:居中 = 球在对准列 ± 近距死区内;车停稳才计驻留。
    let first_hold = !robot.prev_engaged || !robot.prev_hard_stop;
    let hold = grab_hold(robot, &obs, ball_cx, image_w, now, &cfg);

    robot.area_ratio = area_ratio;
    robot.ball_cx = ball_cx;

    eprintln!(
        "[detect] area={area_ratio:.3} ema={:.3} z={:.3}m v={:.2}m/s cx={ball_cx} conf={:.3} engaged={} centered={} settled={}",
        obs.area_ema,
        obs.z_hat,
        obs.closing_speed,
        best.score,
        robot.gate.engaged,
        hold.centered,
        hold.settled
    );

    // 确认驻留:时间窗到点才交接抓取状态机。驻留期间双保险硬停车（STOP+BRAKE）。
    // 第14次修改:停车必须在写黑匣子之前 —— 落盘 sync 实测卡 100~160ms(进线那一帧约六成会遇到),
    // 这期间 ESP32 保持上一帧的爬行指令,车按 5~7cm/s 多走 0.5~0.8cm,正好滑出可抓带。
    if robot.gate.engaged && hold.centered {
        motor.hard_stop();
        if first_hold {
            blackbox_log(&format!(
                "[gate] dwell raw={area_ratio:.3} z={:.3}m v={:.2} cx={ball_cx} settled={} -> hard_stop",
                obs.z_hat, obs.closing_speed, hold.settled
            ));
        }
        if hold.short {
            blackbox_log(&format!(
                "[gate] stopped short ema={:.3} raw={area_ratio:.3} -> creep",
                obs.area_ema
            ));
        }
        // 进线后最近两帧的偏差:精对准判断"车头已停住"用。
        robot.aim_prev = [Some(hold.offset), robot.aim_prev[0]];
        if hold.fired {
            let area = obs.area_ema.max(area_ratio);
            // 第14次修改:停稳了但球心离对准列还远,先单发小转对准再下爪(见 `fine_aim_step`)。
            match fine_aim_step(robot, hold.offset, image_w, area, now, &cfg) {
                FineAim::Fire => {
                    if robot.aim_pulses > 0 {
                        blackbox_log(&format!(
                            "[aim] off={} area={area:.3} pulses={} -> grab",
                            hold.offset, robot.aim_pulses
                        ));
                    }
                    // 太近判据同时看当帧原始面积:ema 有滞后,冲得快时 ema 还在带内、raw 已经贴脸。
                    start_grab(robot, area);
                }
                FineAim::Wait => {
                    // 车头还在动:驻留重新计时,停稳了再量。
                    robot.hold_since = None;
                }
                FineAim::Pulse { turn, ms } => {
                    blackbox_log(&format!(
                        "[aim] off={} area={area:.3} -> pivot {ms}ms @ {} (gain={:.2} boost={} #{})",
                        hold.offset,
                        turn.abs(),
                        robot.aim_gain,
                        robot.aim_boost,
                        robot.aim_pulses
                    ));
                    drive_for(motor, turn, -turn, ms);
                    motor.hard_stop();
                    robot.hold_since = None;
                }
            }
        }
        return Some(hold.offset);
    }
    // 门控没在进线状态(还没到线、或停短后放开):这次进线的精对准进度作废。
    if !robot.gate.engaged {
        robot.aim_reset();
    }

    // 近距无进展兜底:指令一直在发、车却没在逼近 → 后退重追,而不是原地耗到比赛结束。
    if stuck_watch_check(robot, &obs, hold.offset, now, &cfg) {
        blackbox_log(&format!(
            "[stuck] no progress {}ms z={:.3}m off={} -> back off {}ms and re-approach (#{})",
            cfg.chassis.stuck_timeout_ms,
            obs.z_hat,
            hold.offset,
            cfg.chassis.stuck_backoff_ms,
            robot.watch.recoveries
        ));
        let speed = -cfg.chassis.backward_speed;
        drive_for(motor, speed, speed, cfg.chassis.stuck_backoff_ms);
        motor.hard_stop();
        return None;
    }

    // 选项 B：纵向闭环（平方根制动 PD + 抗静摩擦缓爬） + 横向原厂三态直道锁定（含原地转静摩擦自救）。
    // 原地转向纠偏期间（ph=1/2）禁止纵向静摩擦积分器累加，避免转完后突然前冲。
    robot.status = RobotStatus::ChaseTennis;
    let allow_stiction_creep = robot.steer_allows_creep();
    let lon = robot
        .chase
        .step_longitudinal(&obs, robot.gate.engaged, allow_stiction_creep, &cfg);
    let (left_cmd, right_cmd, hard_stop) = servo_step_with_lon(
        hold.offset,
        prev_offset,
        image_w,
        obs.area_ema,
        robot.gate.engaged,
        lon,
        robot,
        motor,
    );
    let offset = hold.offset;

    let phase_id = match robot.steer_phase {
        SteerPhase::Straight => 0u8,
        SteerPhase::Correcting { .. } => 1u8,
        SteerPhase::Settling { .. } => 2u8,
    };
    let phase_changed = phase_id != robot.prev_steer_phase;
    let state_changed = robot.gate.engaged != robot.prev_engaged
        || phase_changed
        || hard_stop != robot.prev_hard_stop
        || obs.outlier_suppressed;
    if state_changed || frame_should_blackbox_log(robot.miss_count) {
        blackbox_log_with_sync(
            &format!(
                "[chase] raw={area_ratio:.3} z={:.3}m v={:.2} cx={ball_cx} off={offset} ph={phase_id} eng={} hs={} out={} st={} ts={} cr={} L={} R={}",
                obs.z_hat,
                obs.closing_speed,
                robot.gate.engaged,
                hard_stop,
                obs.outlier_suppressed,
                lon.stiction_boost,
                robot.turn_stall_frames,
                robot.chase.creep_cmd(),
                left_cmd,
                right_cmd,
            ),
            phase_changed || frame_should_blackbox_sync(),
        );
    }
    robot.prev_engaged = robot.gate.engaged;
    robot.prev_steer_phase = phase_id;
    robot.prev_hard_stop = hard_stop;

    Some(offset)
}

/// 选项 B 横向 + 纵向混合执行：复用原厂已验证稳定的三态直道锁定 `Straight / Correcting / Settling`，
/// 前进速度由纵向闭环 `lon.forward_cmd` 提供；原地转脉冲幅值在静摩擦门限之上，卡死加成跨脉冲累计。
#[allow(clippy::too_many_arguments)]
fn servo_step_with_lon(
    offset: i32,
    prev_offset: Option<i32>,
    image_w: i32,
    area_ratio: f32,
    engaged: bool,
    lon: crate::chase::LongitudinalCmd,
    robot: &mut RobotState,
    motor: &mut Motor,
) -> (i32, i32, bool) {
    let cfg = config::get();
    // 进函数前记下上一帧的相位:判断"这一帧是不是刚起了一发修正脉冲"。
    let was_phase = robot.prev_steer_phase;
    let (l, r, hard_stop) = steer_decision(
        robot,
        offset,
        prev_offset,
        image_w,
        area_ratio,
        engaged,
        lon,
        Instant::now(),
        &cfg,
    );
    // 第14次修改:刚起的那一发近距原地转脉冲要按墙钟跑完(见 `near_pulse_ms`)。
    let pulse = if hard_stop {
        None
    } else {
        near_pulse_ms(robot, was_phase, l, r, offset, image_w, area_ratio, &cfg.chassis)
    };
    if hard_stop {
        // 需要停住的三种情况:已够近、纵向要求硬停、大方位角正在原地对准。
        if engaged || lon.hard_stop || aim_first(offset, image_w, &cfg.chassis) {
            motor.hard_stop();
        } else {
            motor.standby();
        }
    } else if let Some(ms) = pulse {
        // 逐帧相位推进的话,这条指令会被 ESP32 保持到下一帧才换 —— 名义 45ms 实际通电一整帧
        // (55~180ms),一发过冲(见 `NEAR_PULSE_*`)。
        drive_for(motor, l, r, ms);
        // 脉冲跑完直接进静置相位:下一帧不再续发这一发。静置帧照旧给前进分量(已进线则刹住)。
        robot.steer_phase = SteerPhase::Settling {
            until: Instant::now() + Duration::from_millis(cfg.chassis.correct_settle_ms),
        };
        let forward = if engaged || lon.hard_stop {
            0
        } else {
            lon.forward_cmd
        };
        if forward > 0 {
            motor.drive(forward, forward);
        } else {
            motor.hard_stop();
        }
    } else {
        motor.drive(l, r);
    }
    (l, r, hard_stop)
}

/// 这一帧刚起的近距原地转脉冲该通电多久(ms):`Some(ms)` 表示要按墙钟执行,`None` 表示不走这条路
/// (不是脉冲起点、不是等幅反向的原地转、或时长超过 `near_pulse_max_ms` 的大方位角对准 —— 那种
/// 仍由逐帧相位推进,可以按帧提前刹车)。
///
/// `was_phase` 是进 `steer_decision` 之前的上一帧相位编号(1 = 修正脉冲中)。时长与偏差成正比
/// (与 `pulse_ms_in` 同一个公式),但下限换成 `near_pulse_min_ms`:原先的 45ms 下限是为了"恰好占一帧"。
#[allow(clippy::too_many_arguments)]
fn near_pulse_ms(
    robot: &RobotState,
    was_phase: u8,
    l: i32,
    r: i32,
    offset: i32,
    image_w: i32,
    area_ratio: f32,
    chassis: &config::ChassisConfig,
) -> Option<u64> {
    if !matches!(robot.steer_phase, SteerPhase::Correcting { .. }) || was_phase == 1 || l == 0 || l != -r {
        return None;
    }
    let max_ms = chassis.near_pulse_max_ms.max(1);
    let half_width = (image_w / 2).max(1) as f32;
    let norm = (offset.abs() as f32 / half_width).min(1.0);
    let damp = (1.0 - area_ratio.max(0.0)).clamp(chassis.proximity_damp_min, 1.0);
    let want = (chassis.turn_pulse_gain_ms * norm * damp).round().max(1.0) as u64;
    if want > max_ms {
        return None;
    }
    Some(want.max(chassis.near_pulse_min_ms.min(max_ms)))
}

/// 转向 + 纵向的合成决策(不碰硬件):返回 `(左轮, 右轮, 是否应停住)`。
///
/// `chase.rs` 的仿真台架直接调用它 —— 被仿真的就是实车跑的这一份逻辑。此前台架自己抄了一份
/// 简化版(没有斜坡限速、卡死加成按相位清零),第 11 次修改引入的死锁因此在仿真里测不出来。
#[allow(clippy::too_many_arguments)]
pub(crate) fn steer_decision(
    robot: &mut RobotState,
    offset: i32,
    prev_offset: Option<i32>,
    image_w: i32,
    area_ratio: f32,
    engaged: bool,
    lon: crate::chase::LongitudinalCmd,
    now: Instant,
    cfg: &config::Config,
) -> (i32, i32, bool) {
    advance_steer_phase_in(
        robot,
        offset,
        prev_offset,
        image_w,
        area_ratio,
        now,
        &cfg.chassis,
    );

    // 大方位角先原地转对准:对准期间不给前进分量(脉冲之间的静置/直道帧也不给),车停下来转。
    let aiming = aim_first(offset, image_w, &cfg.chassis);
    let forward = if engaged || lon.hard_stop || aiming {
        0
    } else {
        lon.forward_cmd
    };
    // 原地转的三种情形:已够近;球已近到"边走边修"会拿前进量去顶球;方位角大到行驶修正
    // 追不上(差速幅值只有十来个 cmd)—— 这时先把车头转过去,再走直线。
    let inplace = engaged || area_ratio >= cfg.chassis.turn_inplace_area || aiming;
    // 原地转脉冲不带前进分量(两轮等幅反向);行驶修正保留前进分量(差速)。
    let bias = if inplace { 0 } else { forward };
    // 全局转向极性:`[chassis] turn_reverse` 置 true 时镜像左右,追球/搜索/追桶共用。
    let polarity = if cfg.chassis.turn_reverse {
        -1
    } else {
        1
    };

    let target_turn = match robot.steer_phase {
        SteerPhase::Correcting { dir, .. } => {
            if inplace {
                // 原地转:幅值恒定在静摩擦门限之上,运动量由脉冲时长决定。
                // 卡死加成跨脉冲累计:只在偏差真的变了(逐脉冲比较起点偏差)时衰减。
                // 加成是"这辆车今天从这个地面起步需要多少驱动"的估计,属于底盘而不属于相位。
                if robot.prev_steer_phase != 1 {
                    // 首个脉冲没有参照,不记卡死;之后逐脉冲比较起点偏差,变了才算转起来了。
                    if let Some(reference) = robot.pivot_ref_offset {
                        if (reference - offset).abs() >= PIVOT_PROGRESS_PX {
                            robot.turn_stall_frames = robot.turn_stall_frames.saturating_sub(2);
                        } else {
                            robot.turn_stall_frames = robot.turn_stall_frames.saturating_add(2);
                        }
                    }
                    robot.pivot_ref_offset = Some(offset);
                } else if let Some(prev) = prev_offset {
                    // 脉冲进行中偏差已在变化:已经转起来了,撤掉加成。
                    if (prev.abs() - offset.abs()).abs() >= PIVOT_PROGRESS_PX {
                        robot.turn_stall_frames = robot.turn_stall_frames.saturating_sub(2);
                    }
                }
                let boost = ((robot.turn_stall_frames / 2) as i32 * 2)
                    .min(cfg.chassis.pivot_stall_boost_max.max(0));
                steer_turn(dir, cfg.chassis.turn_pulse_speed + boost, polarity)
            } else {
                robot.turn_stall_frames = 0;
                steer_turn(
                    dir,
                    smooth_turn_amplitude(offset, image_w, area_ratio, &cfg.chassis),
                    polarity,
                )
            }
        }
        // 直道/静置不清 turn_stall_frames:球偏离车道时相位每 3 帧就循环一圈,
        // 按相位清零等于每个脉冲都从零加起,加成永远到不了能让车动的那一档。
        SteerPhase::Straight | SteerPhase::Settling { .. } => 0,
    };

    let turn = if target_turn == 0 {
        robot.smooth_turn = 0.0;
        0
    } else if inplace {
        // 原地转幅值一步到位。斜坡从 0 每帧 +7 地爬,1~2 帧的短脉冲就永远停在第一档
        // (≈17% PWM,低于原地转的起动门限)—— "柔和"在这里的实际含义是"不动"。
        robot.smooth_turn = target_turn as f32;
        target_turn
    } else {
        // 行驶中的差速修正保留斜率限制:起转或反向切向时按 ±7~10 cmd/帧平顺过渡,左右更柔和稳准。
        let target = target_turn as f32;
        let step = if target.signum() != robot.smooth_turn.signum() && robot.smooth_turn.abs() > 0.5 {
            10.0
        } else {
            7.0
        };
        robot.smooth_turn += (target - robot.smooth_turn).clamp(-step, step);
        if robot.smooth_turn.abs() < 0.5 {
            robot.smooth_turn = 0.0;
            0
        } else {
            robot.smooth_turn.round() as i32
        }
    };

    if servo_log() {
        eprintln!(
            "[servo] offset={offset} phase={:?} turn={turn} fwd={forward} bias={bias} hs={} brake={:.2} L={} R={}",
            robot.steer_phase,
            lon.hard_stop,
            brake_scale_in(offset, prev_offset, &cfg.chassis),
            bias + turn,
            bias - turn
        );
    }

    // 记下本帧相位,供下一个脉冲起点判断"上一个脉冲让偏差变了没有"。
    robot.prev_steer_phase = match robot.steer_phase {
        SteerPhase::Straight => 0,
        SteerPhase::Correcting { .. } => 1,
        SteerPhase::Settling { .. } => 2,
    };

    if turn == 0 {
        if forward == 0 {
            return (0, 0, true);
        }
        return (forward, forward, false);
    }
    (bias + turn, bias - turn, false)
}

/// 对准列(像素):画面中心 + `grab_aim_offset_px`。爪子轴线相对相机轴线若有装配偏心,
/// 靠视觉闭环把球对到爪子那一列来补,而不是对准之后再开环转一下。
fn aim_center(image_w: i32, cfg: &config::Config) -> i32 {
    image_w / 2 + scaled_px_in(cfg.grab.grab_aim_offset_px, image_w, &cfg.chassis)
}

/// 方位角是否大到该先原地转对准(偏差 ≥ `pivot_offset_px`):这时不只是改用原地转,
/// 还要停住车 —— 否则脉冲之间的直道/静置帧照旧满速前进,车一边点转一边往前冲,
/// 方位角反而越拉越大(仿真里 0.335m 处偏差 -216px 一路冲到 -311px、停在球的侧旁)。
pub(crate) fn aim_first(offset: i32, image_w: i32, chassis: &config::ChassisConfig) -> bool {
    offset.abs() >= scaled_px_in(chassis.pivot_offset_px, image_w, chassis)
}

/// "够近且居中"的驻留判定(`grab_hold` 的结果)。
#[derive(Clone, Copy, Debug)]
pub(crate) struct GrabHold {
    /// 球中心相对对准列的偏差(像素,右正)。
    pub offset: i32,
    /// 球是否落在对准列 ± 近距死区内。
    pub centered: bool,
    /// 车速是否已低于 `grab_fire_max_speed`(停稳才计驻留)。
    pub settled: bool,
    /// 驻留到点,可以下爪。
    pub fired: bool,
    /// 这一帧判"停在了带外偏远处"并放开了门控:纵向闭环会再爬一拍(只供日志)。
    pub short: bool,
}

/// 推进抓取门控并给出居中/停稳/触发三个状态,同时更新 `robot` 里与"够近且居中"绑定的状态
/// (不碰硬件、不打日志)。`chase.rs` 的仿真台架与实车 `handle_detections` 共用这一份。
pub(crate) fn grab_hold(
    robot: &mut RobotState,
    obs: &crate::chase::ChaseObservation,
    ball_cx: i32,
    image_w: i32,
    now: Instant,
    cfg: &config::Config,
) -> GrabHold {
    let offset = ball_cx - aim_center(image_w, cfg);
    let center_margin = proximity_center_margin_in(image_w, obs.area_ema, &cfg.chassis);
    let centered = offset.abs() <= center_margin;
    // 车已停稳才允许计驻留:滑行中面积还在涨,此刻下爪抓到的是滑停后的位置。
    let stopped = obs.closing_speed.abs() <= cfg.grab.grab_fire_max_speed.max(0.0);
    // 车头也已停住:原地转的余转还会带着球扫过画面,这时球虽在中线上,爪子却在跟着车头横扫。
    let max_swing = scaled_px_in(cfg.grab.grab_fire_max_swing_px, image_w, &cfg.chassis);
    let swinging = robot
        .last_hold_offset
        .is_some_and(|prev| (offset - prev).abs() > max_swing);
    robot.last_hold_offset = Some(offset);
    let settled = stopped && !(max_swing > 0 && swinging);

    // 预测滑停点:按现在的速度,车还要再滑 v·τ + v²/2a 才停住(与纵向闭环同一套制动模型)。
    // 门控此前看滞后的面积:爬行速度下这一段就有 1cm 多 —— 12-19 下午 27 次到线有 14 次因此滑进了
    // "太近"区。速度先滤一帧,且只在爬行/低速段(≤ GATE_LEAD_MAX_SPEED)用它:减速段里 α-β 的速度
    // 读数比真实车速高近一倍(滞后),会把预测点甩到线前十几厘米处提前停车;快速逼近的收油
    // 仍由纵向闭环的滑停预测负责。车停住后速度归零,预测点就落回实测面积。
    let v_pos = obs
        .closing_speed
        .max(robot.speed_recent)
        .clamp(0.0, GATE_LEAD_MAX_SPEED);
    let v_lead = match robot.v_stop {
        Some(prev) => {
            let next = prev + 0.5 * (v_pos - prev);
            robot.v_stop = Some(next);
            next
        }
        None => {
            robot.v_stop = Some(v_pos);
            v_pos
        }
    };
    let a_brake = cfg.chassis.chase_brake_decel.max(0.10);
    let lag = cfg.chassis.chase_brake_lag_s.max(0.0);
    // 滞后项随实测滑行自适应缩放;动能项是物理,不缩放。
    let lead = robot.lead_scale * v_lead * lag + v_lead * v_lead / (2.0 * a_brake);
    let z_stop = (obs.z_hat - lead).max(0.03);
    let area_stop = ((cfg.chassis.chase_dist_scale.max(0.01) / z_stop).powi(2)).clamp(0.0, 1.0);
    let gate_fired = robot
        .gate
        .step_with_ema(area_stop.max(obs.area_ema), centered, settled, cfg, now);
    let mut fired = false;
    let mut short = false;
    if robot.gate.engaged && centered {
        // 进入抓球线后等车真正停住、面积收敛,再交接抓取(此前一进门控就下爪,决策用的是滑行中的读数)。
        let since = *robot.hold_since.get_or_insert(now);
        fired = gate_fired
            && now.duration_since(since) >= Duration::from_millis(cfg.grab.grab_settle_ms);
        if fired && obs.area_ema < cfg.grab.grab_area {
            // 停在了带外偏远处(预测的滑行比实际长):放开门控,让纵向闭环再爬一拍。不抓 ——
            // 实测偏远处直接抓全部空抓;也不退。这一颗球余下的逼近少扣一半滑行。
            robot.gate.disengage();
            robot.hold_since = None;
            robot.lead_scale = (robot.lead_scale * 0.5).max(LEAD_SCALE_MIN);
            fired = false;
            short = true;
        }
        robot.prev_engaged = true;
        robot.prev_hard_stop = true;
        robot.turn_stall_frames = 0;
        robot.smooth_turn = 0.0;
        robot.status = RobotStatus::GrabTennis;
        robot.steer_phase = SteerPhase::Straight;
    } else {
        robot.hold_since = None;
    }
    GrabHold {
        offset,
        centered,
        settled,
        fired,
        short,
    }
}

/// 停稳后精对准这一帧该做什么(见 `fine_aim_step`)。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FineAim {
    /// 下爪:球已在爪子那一列附近,或者不在可抓带(交给 `start_grab` 判抓/退),或者次数/时间用完。
    Fire,
    /// 车头还在动:继续刹着,等它真停住再量(驻留计时也重新起算)。
    Wait,
    /// 朝球心方向单发一个原地转脉冲。
    Pulse { turn: i32, ms: u64 },
}

/// 停稳后的精对准(第14次修改):进线并停稳之后,球心离对准列还远就先不下爪,单发一个小转再量。
///
/// 调用时机是 `grab_hold` 已经给出 `fired`(车进了居中门限、停稳且驻留到点)。此时:
/// - 偏差 ≤ `AIM_TIGHT_PX` → 下爪;
/// - 不在可抓带 → 交给 `start_grab`(太近后退 / 停短回追),别在错误的距离上浪费对准;
/// - 否则等车头真停住(近两帧偏差几乎不变)→ 朝球心发一发原地转脉冲。脉冲之后由调用方重新起算驻留,
///   车停稳、再次到点时回到这里复判;最多 `AIM_MAX_PULSES` 发、`AIM_TIMEOUT_MS`,用完照旧下爪。
///
/// 每一发之后比较起点偏差:没动就给转速加一档(静摩擦),动了就撤 —— 与追球的原地转卡死自救同一个思路。
fn fine_aim_step(
    robot: &mut RobotState,
    offset: i32,
    image_w: i32,
    area: f32,
    now: Instant,
    cfg: &config::Config,
) -> FineAim {
    let since = *robot.aim_since.get_or_insert(now);
    if now.duration_since(since) >= Duration::from_millis(AIM_TIMEOUT_MS) {
        return FineAim::Fire;
    }
    let tight = scaled_px_in(AIM_TIGHT_PX, image_w, &cfg.chassis);
    if offset.abs() <= tight {
        return FineAim::Fire;
    }
    // 不在可抓带:距离的事先解决(太近要退、停短要再爬),退/爬完了自然会回到这里。
    if area >= cfg.grab.grab_area_max || area < cfg.grab.grab_area || robot.aim_pulses >= AIM_MAX_PULSES {
        return FineAim::Fire;
    }
    // 车头必须已经停住才量:脉冲之后的余转还在带着球走。
    let [prev, prev2] = robot.aim_prev;
    let still = prev.is_some_and(|p| (p - offset).abs() <= AIM_STABLE_PX)
        && prev2.is_some_and(|p| (p - offset).abs() <= AIM_STABLE_PX);
    if !still {
        return FineAim::Wait;
    }
    // 上一发的效果(第一发没有参照):朝中线走了多少像素,顺带量出"每 ms 走多少像素"。
    if let Some(off0) = robot.aim_ref.take() {
        let progress = (off0 - offset) * off0.signum();
        if progress >= AIM_STALL_PX {
            let measured =
                (progress as f32 / (robot.aim_ms as f32 + AIM_LATENCY_MS)).clamp(0.5, 5.0);
            robot.aim_gain = if robot.aim_gain > 0.0 {
                0.5 * (robot.aim_gain + measured)
            } else {
                measured
            };
            robot.aim_boost = (robot.aim_boost - 2).max(0);
        } else {
            robot.aim_boost += AIM_STALL_STEP;
        }
    }
    // 通电时长按实测增益反推(扣掉指令延迟),只转剩余偏差的 90%;夹在 AIM_MIN/MAX_MS 之间。
    let gain = if robot.aim_gain > 0.0 {
        robot.aim_gain
    } else {
        AIM_GAIN_PX_PER_MS
    };
    let need = offset.unsigned_abs() as f32 * 0.9 / gain;
    let ms = need.clamp(AIM_MIN_MS as f32, AIM_MAX_MS as f32).round() as u64;
    // 卡死加成:没转起来就给转速加一档,总加成不超过原地转的卡死上限。
    let boost = robot.aim_boost.clamp(0, PIVOT_STALL_BOOST_MAX);
    let polarity = if cfg.chassis.turn_reverse { -1 } else { 1 };
    let turn = steer_turn(
        offset.signum(),
        cfg.chassis.turn_pulse_speed.max(20) + boost,
        polarity,
    );
    robot.aim_pulses += 1;
    robot.aim_ref = Some(offset);
    robot.aim_ms = ms;
    FineAim::Pulse { turn, ms }
}

/// 近距无进展看门狗:任何基于模型的静摩擦补偿都可能在新地面/低电量下失效,这条是兜底。
///
/// z 低于 `stuck_watch_z` 时开始盯:等效距离或偏差连续 `stuck_timeout_ms` 没有实质改善
/// (STUCK_PROGRESS_*),就判定卡死。实测死锁时 18~22 秒原地不动,这条把最坏情况压到
/// "时限 + 一次后退"。返回 `true` 时已复位观测器/门控/转向状态,调用方负责发后退脉冲。
pub(crate) fn stuck_watch_check(
    robot: &mut RobotState,
    obs: &crate::chase::ChaseObservation,
    offset: i32,
    now: Instant,
    cfg: &config::Config,
) -> bool {
    if cfg.chassis.stuck_timeout_ms == 0 || obs.z_hat > cfg.chassis.stuck_watch_z {
        robot.watch = ProgressWatch::default();
        return false;
    }
    let off = offset.abs();
    let w = &mut robot.watch;
    let started = w.since.is_some();
    let improved = started
        && (obs.z_hat <= w.best_z - STUCK_PROGRESS_Z_M || off <= w.best_off - STUCK_PROGRESS_PX);
    if !started || improved {
        if !started {
            w.best_z = obs.z_hat;
            w.best_off = off;
        } else {
            w.best_z = w.best_z.min(obs.z_hat);
            w.best_off = w.best_off.min(off);
        }
        w.since = Some(now);
        return false;
    }
    // 不够"实质改善"的小变化也记入最佳值:否则慢速爬行每挪一点都重新计时,等于没有看门狗。
    w.best_z = w.best_z.min(obs.z_hat);
    w.best_off = w.best_off.min(off);
    let Some(since) = w.since else {
        return false;
    };
    if now.duration_since(since) < Duration::from_millis(cfg.chassis.stuck_timeout_ms) {
        return false;
    }

    let recoveries = w.recoveries + 1;
    robot.begin_chase();
    robot.watch.recoveries = recoveries;
    true
}

/// 每帧一次的转向决策（保留供既有单元测试验证）。
#[cfg(test)]
#[allow(dead_code)]
fn servo_step(
    offset: i32,
    prev_offset: Option<i32>,
    image_w: i32,
    area_ratio: f32,
    engaged: bool,
    robot: &mut RobotState,
    motor: &mut Motor,
) {
    advance_steer_phase(
        robot,
        offset,
        prev_offset,
        image_w,
        area_ratio,
        Instant::now(),
    );

    let forward = straight_forward(area_ratio, engaged);
    // 脉冲的前进分量:远处边走边修,近了归零 → 两轮等幅反向,原地转。
    let bias = turn_forward_bias(forward, area_ratio);
    // 全局转向极性:`[chassis] turn_reverse` 置 true 时镜像左右,追球/搜索/追桶共用。
    let polarity = if config::get().chassis.turn_reverse {
        -1
    } else {
        1
    };
    let turn = match robot.steer_phase {
        SteerPhase::Correcting { dir, .. } => steer_turn(dir, turn_amplitude(area_ratio), polarity),
        SteerPhase::Straight | SteerPhase::Settling { .. } => 0,
    };

    if servo_log() {
        eprintln!(
            "[servo] offset={offset} phase={:?} turn={turn} fwd={forward} bias={bias} brake={:.2} L={} R={}",
            robot.steer_phase,
            brake_scale(offset, prev_offset),
            bias + turn,
            bias - turn
        );
    }

    if turn == 0 {
        // 非脉冲段不看 bias:直线段该走还得走,不然近处永远靠不上去。
        if forward == 0 {
            // engage 后目标已钉死在触球前:站等居中时用刹死而不是 standby,
            // CMD_STOP 滑行会把确认驻留期间剩下的距离全部滑进触球。
            if engaged {
                motor.brake();
            } else {
                motor.standby();
            }
        } else {
            // 同值下发 = 严格直线。
            motor.drive(forward, forward);
        }
        return;
    }
    // 远处保留前进分量:两轮同向滚动,不会因为"原地转那点力矩过不了静摩擦"而卡住;
    // 近处(bias = 0)等幅反向 = 原地转,转完由直线段负责往前靠。
    motor.drive(bias + turn, bias - turn);
}

/// 把名义转向 `dir`(±1)与全局极性 `polarity`(±1)合成轮用的转向量。
/// `polarity` 来自 `[chassis] turn_reverse`:通道与物理左右反接的底盘用它把
/// 追球 / 搜索两条闭回路一起翻回正确方向(见 servo_step / handle_detections)。
/// 抓取盲转不接本极性,方向由 `[grab] grab_turn_direction` 单独指定。
fn steer_turn(dir: i32, amplitude: i32, polarity: i32) -> i32 {
    dir * amplitude * polarity
}

/// 直线段的前进速度（保留供既有单元测试验证）。
#[cfg(test)]
fn straight_forward(area_ratio: f32, engaged: bool) -> i32 {
    if engaged {
        0
    } else {
        approach_speed(area_ratio)
    }
}

/// 修正脉冲里保留多少前进分量:远处给全量(边走边修的差速),近处归零(原地转)。
/// (实战路径 `servo_step_with_lon` 直接按 `inplace` 取 0 / forward;这里保留给既有测试。)
#[cfg(test)]
fn turn_forward_bias(forward: i32, area_ratio: f32) -> i32 {
    if area_ratio >= config::get().chassis.turn_inplace_area {
        0
    } else {
        forward
    }
}

/// 修正脉冲的转向幅值（保留供既有测试验证）。
#[cfg(test)]
fn turn_amplitude(area_ratio: f32) -> i32 {
    let chassis = config::get().chassis;
    if area_ratio >= chassis.turn_inplace_area {
        chassis.turn_pulse_speed
    } else {
        chassis.turn_pulse_speed_diff
    }
}

/// 平滑比例转向幅值：按超出死区的归一化偏移量在 `[柔和下限, 配置上限]` 内线性缩放，
/// 小偏移不再猛抽满幅，大偏移仍能干脆收敛；原地转下限托底在 ≥20（高于实测 21.5% 静摩擦线）。
fn smooth_turn_amplitude(
    offset: i32,
    image_w: i32,
    area_ratio: f32,
    chassis: &config::ChassisConfig,
) -> i32 {
    let half_w = (image_w / 2).max(1) as f32;
    let break_px = scaled_px(chassis.lane_break_px, image_w) as f32;
    let excess = ((offset.abs() as f32 - break_px).max(0.0) / (half_w - break_px).max(1.0))
        .clamp(0.0, 1.0);
    if area_ratio >= chassis.turn_inplace_area {
        let min_amp = ((chassis.turn_pulse_speed * 4) / 5).max(18) as f32;
        let max_amp = chassis.turn_pulse_speed.max(min_amp as i32) as f32;
        (min_amp + (max_amp - min_amp) * excess).round() as i32
    } else {
        let min_amp = (chassis.turn_pulse_speed_diff / 2).max(5) as f32;
        let max_amp = chassis.turn_pulse_speed_diff.max(min_amp as i32) as f32;
        (min_amp + (max_amp - min_amp) * excess).round() as i32
    }
}

/// 调参开关:AKARS_SERVO_LOG=1 时每帧打印转向决策(默认关,省串口带宽)。
fn servo_log() -> bool {
    std::env::var("AKARS_SERVO_LOG").is_ok()
}

/// 功能开关：「抓起来 → 追桶 → 放进桶」流程，由配置文件
/// `[bucket] chase_bucket` 决定（缺省开）；临时调试还可用 `AKARS_NO_BUCKET`
/// 环境变量强制关掉，不必改卡上的配置。
fn bucket_enabled() -> bool {
    config::get().bucket.chase_bucket && std::env::var("AKARS_NO_BUCKET").is_err()
}

/// 推进转向阶段（读全局配置；仿真台架用 [`advance_steer_phase_in`] 显式传配置,
/// 否则被测的转向行为和台架手里的 `akars.toml` 不是同一组参数）。
#[cfg(test)]
fn advance_steer_phase(
    robot: &mut RobotState,
    offset: i32,
    prev_offset: Option<i32>,
    image_w: i32,
    area_ratio: f32,
    now: Instant,
) {
    advance_steer_phase_in(
        robot,
        offset,
        prev_offset,
        image_w,
        area_ratio,
        now,
        &config::get().chassis,
    )
}

fn advance_steer_phase_in(
    robot: &mut RobotState,
    offset: i32,
    prev_offset: Option<i32>,
    image_w: i32,
    area_ratio: f32,
    now: Instant,
    chassis: &config::ChassisConfig,
) {
    match robot.steer_phase {
        SteerPhase::Straight => {
            if offset.abs() > scaled_px_in(chassis.lane_break_px, image_w, chassis) {
                let dir = if offset >= 0 { 1 } else { -1 };
                // 与 `steer_decision` 同一口径:近到"边走边修会顶球"、或方位角大到要先对准,
                // 这个脉冲是原地转,时长下限用 `turn_pulse_min_inplace_ms`。
                let inplace = area_ratio >= chassis.turn_inplace_area
                    || aim_first(offset, image_w, chassis);
                robot.steer_phase = SteerPhase::Correcting {
                    until: now
                        + Duration::from_millis(pulse_ms_in(
                            offset, image_w, area_ratio, inplace, chassis,
                        )),
                    dir,
                };
            }
        }
        SteerPhase::Correcting { until, .. } => {
            // 提前结束脉冲的两种情况:预测刹车说到位了,或者偏差已经翻号(转过头)。
            let braked = brake_scale_in(offset, prev_offset, chassis) <= 0.0;
            let flipped = matches!(
                prev_offset,
                Some(prev) if prev != 0 && offset != 0 && prev.signum() != offset.signum()
            );
            if braked || flipped || now >= until {
                robot.steer_phase = SteerPhase::Settling {
                    until: now + Duration::from_millis(chassis.correct_settle_ms),
                };
            }
        }
        SteerPhase::Settling { until } => {
            if now >= until {
                robot.steer_phase = SteerPhase::Straight;
            }
        }
    }
}

/// 修正脉冲时长:幅值恒定,时长正比于偏差(时间平均 = 细修正),夹在实测区间内。
#[cfg(test)]
fn pulse_ms(offset: i32, image_w: i32, area_ratio: f32) -> u64 {
    pulse_ms_in(offset, image_w, area_ratio, false, &config::get().chassis)
}

/// 修正脉冲时长:幅值恒定,时长正比于偏差(时间平均 = 细修正),夹在实测区间内。
/// `inplace` = 这一发是原地转:时长下限改用 `turn_pulse_min_inplace_ms`(可取到一帧以内,
/// 让每个近距脉冲恰好占 1 帧 —— 2 帧的脉冲一次转 ~70px,比车道阈值 24px 大得多,只会来回摆)。
fn pulse_ms_in(
    offset: i32,
    image_w: i32,
    area_ratio: f32,
    inplace: bool,
    chassis: &config::ChassisConfig,
) -> u64 {
    let half_width = (image_w / 2).max(1) as f32;
    let norm = (offset.abs() as f32 / half_width).min(1.0);
    let damp = (1.0 - area_ratio.max(0.0)).clamp(chassis.proximity_damp_min, 1.0);
    let max_ms = chassis.turn_pulse_max_ms;
    let min_ms = if inplace {
        chassis.turn_pulse_min_inplace_ms.min(max_ms)
    } else {
        chassis.turn_pulse_min_ms.min(max_ms)
    };
    (chassis.turn_pulse_gain_ms * norm * damp)
        .round()
        .clamp(min_ms as f32, max_ms as f32) as u64
}

/// 按参考帧宽等比缩放一个像素阈值。
fn scaled_px(px: i32, image_w: i32) -> i32 {
    scaled_px_in(px, image_w, &config::get().chassis)
}

fn scaled_px_in(px: i32, image_w: i32, chassis: &config::ChassisConfig) -> i32 {
    ((px as f32) * image_w as f32 / chassis.reference_frame_width)
        .round()
        .max(1.0) as i32
}

/// 预测刹车系数:1.0 = 全速转,0.0 = 停止转向。
#[cfg(test)]
fn brake_scale(offset: i32, prev_offset: Option<i32>) -> f32 {
    brake_scale_in(offset, prev_offset, &config::get().chassis)
}

fn brake_scale_in(offset: i32, prev_offset: Option<i32>, chassis: &config::ChassisConfig) -> f32 {
    let Some(prev) = prev_offset else {
        return 1.0;
    };
    let travel = (prev.abs() - offset.abs()) as f32;
    if travel <= 0.0 {
        // 没在收敛(还没转起来,或被前进带来的方位变化抵消)→ 不刹车。
        return 1.0;
    }
    let margin = chassis.brake_travel_margin;
    let room = offset.abs() as f32;
    ((room - travel) / (travel * (margin - 1.0))).clamp(0.0, 1.0)
}

/// 抽样写黑匣子日志的节流计数：每 10 帧写 1 行（~0.55s），每 30 帧强制 `sync_data()` 落盘一次
/// （关键状态切换仍立即 `sync_data()`），兼顾满 18 FPS 实时性与断电 0 丢数据。
static BLACKBOX_TICK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn frame_should_blackbox_log(_miss_count: i32) -> bool {
    let n = BLACKBOX_TICK.fetch_add(1, Ordering::Relaxed);
    n % 10 == 0
}

fn frame_should_blackbox_sync() -> bool {
    let n = BLACKBOX_TICK.load(Ordering::Relaxed);
    n % 30 == 0
}

/// 接近速度平滑分级（保留供单元测试验证）。
#[cfg(test)]
fn approach_speed(area_ratio: f32) -> i32 {
    let cfg = config::get();
    let grab = cfg.grab.grab_area.max(0.01);
    let far = cfg.chassis.chase_far_area.clamp(0.001, grab - 0.002);
    let mid = cfg.chassis.chase_mid_area.clamp(far + 0.001, grab - 0.001);
    let v_far = cfg.chassis.chase_speed_far as f32;
    let v_mid = cfg.chassis.chase_speed_mid as f32;
    let v_near = cfg.chassis.chase_speed_near as f32;

    if area_ratio >= grab {
        0
    } else if area_ratio < far {
        cfg.chassis.chase_speed_far
    } else if area_ratio < mid {
        // 在物理距离 z = 1/√area 上线性插值，减速体感匀速平滑。
        let z_far = 1.0 / far.sqrt();
        let z_mid = 1.0 / mid.sqrt();
        let z = 1.0 / area_ratio.max(0.0001).sqrt();
        let t = ((z_far - z) / (z_far - z_mid).max(1e-4)).clamp(0.0, 1.0);
        (v_far + (v_mid - v_far) * t).round().clamp(0.0, 100.0) as i32
    } else {
        let t = ((area_ratio - mid) / (grab - mid).max(1e-4)).clamp(0.0, 1.0);
        (v_mid + (v_near - v_mid) * t).round().clamp(0.0, 100.0) as i32
    }
}

/// 后退脉冲结束后的静止观测窗(ms):车已刹停,等抓取序列期间持续观测的
/// EMA 吃进几帧新读数再复判。没有这段窗,复判用的还是后退前的贴脸读数,
/// 就会一段接一段无限退。第14次修改起它只是下限:窗到期后还要读数连续稳定
/// (`backoff_settled`)才算停稳,因为刹车滞后约 0.27s,车这时常常还在倒滑。
const BACKOFF_SETTLE_MS: u64 = 200;

/// 一段后退脉冲:墙钟定时跑满 `ms`,结束立即刹车。
///
/// 旧实现由逐帧状态机推进(每帧发一次后退、下一帧才判断到期),而 ESP32 锁存
/// 目标速度 —— 帧一卡轮子就跟着多转一段,"偶尔大幅后退"就是这么来的。
fn backoff_pulse(motor: &mut Motor, ms: u64) {
    let speed = -config::get().chassis.backward_speed;
    drive_for(motor, speed, speed, ms.max(20));
    motor.hard_stop();
}

/// 后退观测窗的"停稳"判定(第14次修改):最短窗到期后,原始面积比连续 `BACKOFF_STABLE_FRAMES` 帧
/// 变化不超过 `BACKOFF_STABLE_AREA` 才算车已停住;超过最长窗还在变(球被碰走/读数异常)就按现有
/// 读数硬判,不能无限等。调用方保证每帧都已刷新 `backoff_raw`/`backoff_raw_prev`。
fn backoff_settled(robot: &mut RobotState, now: Instant, until: Instant) -> bool {
    if now < until {
        return false;
    }
    if now >= until + Duration::from_millis(BACKOFF_SETTLE_MAX_MS) {
        return true;
    }
    let stable_now = match (robot.backoff_raw, robot.backoff_raw_prev) {
        (Some(raw), Some(prev)) => (raw - prev).abs() <= BACKOFF_STABLE_AREA,
        _ => false,
    };
    robot.backoff_stable = if stable_now {
        robot.backoff_stable.saturating_add(1)
    } else {
        0
    };
    robot.backoff_stable >= BACKOFF_STABLE_FRAMES
}

/// 确认够近且居中后进入抓取序列。太近的话先安排一段后退,否则直接开始左转微调。
fn start_grab(robot: &mut RobotState, area_ratio: f32) {
    let cfg = config::get();
    robot.begin_chase();
    robot.backoff_retries = 0;

    if area_ratio >= cfg.grab.grab_area_max {
        eprintln!("[grab] too close, backing up first");
        blackbox_log(&format!(
            "[grab] start_grab ema={area_ratio:.3} >= max={:.3} -> Backoff",
            cfg.grab.grab_area_max
        ));
        // 停进了"太近"区:这一轮余下的逼近多扣一半滑行(预测偏短)。
        robot.lead_scale = (robot.lead_scale * 1.5).min(LEAD_SCALE_MAX);
        // 第14次修改:第一发只退一小步,停稳后看读数够不够,不够下一发再加长。
        robot.backoff_ms = cfg.grab.grab_backoff_ms.max(20);
        robot.grab_phase = GrabPhase::Backoff;
    } else {
        blackbox_log(&format!(
            "[grab] start_grab ema={area_ratio:.3} -> grab (blind_turn={} dir={:?})",
            cfg.grab.grab_turn_count, cfg.grab.grab_turn_direction
        ));
        robot.grab_phase = GrabPhase::Turn;
    }
}

/// 抓取序列走完最后一格之后的去向。
///
/// `verdict` 是抬臂结束时读回的夹爪判定:`Missed`(空合)时球根本不在爪上,
/// 无论 `bucket_mode` 都不能往下走 —— 去追桶就是抱着空爪跑一圈,
/// 所以直接走开爪归位的收尾,回追球重新逼近。
///
/// `bucket_mode` 为真且夹到了球:球已在手上,不进放开的三段收尾,而是直接转入
/// “追蓝桶 → 放进桶”流程(`robot.bucket.start()`),由主循环的 `bucket.is_active()`
/// 分支接管。为假(旧行为):回初始位置 → 原地松爪 → 继续追球。
///
/// 单独抽出来是因为 `arm.grab()` 阻塞约 3.7s(`arm.rs:62-75`),想验证这一段就得绕开它。
#[cfg(test)]
fn finish_grab(robot: &mut RobotState, now: Instant, bucket_mode: bool, verdict: GrabVerdict) {
    let mut dummy_motor = Motor::mock();
    finish_grab_with_motor(robot, now, bucket_mode, verdict, &mut dummy_motor);
}

fn finish_grab_with_motor(
    robot: &mut RobotState,
    now: Instant,
    bucket_mode: bool,
    verdict: GrabVerdict,
    motor: &mut Motor,
) {
    if matches!(verdict, GrabVerdict::Missed { .. }) {
        // 空合:开爪归位后回追球,重新走一轮 追球 → 抓球,不进桶流程。
        eprintln!("[grab] empty claw -> reopen, resume chase instead of the next stage");
        robot.gate.reset();
        robot.chase.reset();
        robot.prev_engaged = false;
        robot.prev_steer_phase = 0;
        robot.turn_stall_frames = 0;
        robot.smooth_turn = 0.0;
        robot.search_ramp = 0;
        robot.prev_hard_stop = false;
        robot.steer_phase = SteerPhase::Straight;
        robot.grab_phase = GrabPhase::Closing {
            until: now + Duration::from_millis(config::get().grab.grab_close_ms),
        };
        return;
    }
    if bucket_mode {
        // 与桶流程唯一的分岔点:不松爪,按上层规划方向（或默认方向）立刻扫桶。
        eprintln!("[bucket] ball held -> searching for bucket");
        robot.grab_phase = GrabPhase::Idle;
        robot.status = RobotStatus::ChaseTennis;
        robot.gate.reset();
        robot.chase.reset();
        robot.prev_engaged = false;
        robot.prev_steer_phase = 0;
        robot.smooth_turn = 0.0;
        robot.search_ramp = 0;
        robot.turn_stall_frames = 0;
        robot.prev_hard_stop = false;
        robot.miss_count = 0;
        robot.steer_phase = SteerPhase::Straight;
        // 找桶起手"回到来时的桶":按方向记忆算出来时的桶在车头哪一侧、约几拍远,先朝那边不停看
        // 连续转掉一大段,再停下逐拍扫完剩下的。记忆里没有目标方位就沿用普通扫描。
        let cfg = config::get();
        let step_deg = 360.0 / cfg.chassis.scan_steps_per_turn.max(2) as f32;
        let plan = robot.ret.plan(step_deg, cfg.chassis.return_jump_lead_deg);
        if let Some(p) = plan {
            blackbox_log(&format!(
                "[return] bucket bearing={}deg (expect {} steps) moved={} -> jump {}ms",
                p.bearing_deg,
                p.expect_steps,
                robot.ret.was_moved(),
                p.jump_ms
            ));
        }
        let (dir, expect, jump) = match plan {
            Some(p) => (
                Some(if p.dir >= 0 {
                    config::BucketSearchDirection::Left
                } else {
                    config::BucketSearchDirection::Right
                }),
                p.expect_steps,
                p.jump_ms,
            ),
            None => (None, 0, 0),
        };
        robot
            .bucket
            .start_and_search_with_hint(motor, None, dir, expect, jump);
        return;
    }
    robot.smooth_turn = 0.0;
    robot.search_ramp = 0;
    robot.grab_phase = GrabPhase::Closing {
        until: now + Duration::from_millis(config::get().grab.grab_close_ms),
    };
}

/// Backoff 到期的复判结果。旧行为是"盲退固定时长就直接盲转",退没退到位
/// 全看电池/地面;现在用抓取序列期间持续观测的 ema 重新量一次再分支。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BackoffNext {
    /// 仍然太近(面积达上限或球底仍出镜头)且重试未封顶:再退一段。
    ReBackoff,
    /// 落在可抓带 `[grab_area, grab_area_max)` 内:进抓取。
    Turn,
    /// 退到带外偏远/球丢了/封顶仍贴脸:取消本次抓取,回追球重新逼近。
    Abort,
}

fn backoff_next(area: f32, clipped: bool, cfg: &config::Config, retries: u32) -> BackoffNext {
    // 640x360 画面下，抓球甜点（area ≈ 0.42..0.52）的球框直径已达 310~345px，正常完整圆球
    // 中心略偏下就会自然触及底边余量（y2 ≥ 356），但并非贴脸裁切。
    // 因此仅在以下三类真正过近/裁切失真时继续后退：
    // 1) 面积已达 grab_area_max；
    // 2) 贴边且面积已逼近上限（≥ 0.90 * grab_area_max，覆盖长宽差削矮畸变）；
    // 3) 贴边且面积异常偏低（< 0.85 * grab_area，覆盖大半个球已出底边导致面积塌陷）。
    let near_max_clipped = area >= cfg.grab.grab_area_max * 0.90;
    let lost_low_clipped = area < cfg.grab.grab_area * 0.85;
    let too_close =
        area >= cfg.grab.grab_area_max || (clipped && (near_max_clipped || lost_low_clipped));
    if too_close && retries < GRAB_BACKOFF_RETRY_MAX {
        BackoffNext::ReBackoff
    } else if too_close {
        // 重试封顶仍贴脸:盲转硬抓比放弃危险得多,回追球重新平滑逼近。
        BackoffNext::Abort
    } else if area < cfg.grab.grab_area {
        // 退到了带外偏远处:别硬抓(12-19 下午后退后落在 0.375/0.407 的两次直接抓全部空抓),
        // 回追球由纵向闭环重新爬进带内。
        BackoffNext::Abort
    } else {
        BackoffNext::Turn
    }
}

/// 推进抓取状态机:每段只在进入时发一次指令,到期后切换下一段。
/// 底盘指令按帧重发(ESP32 锁存目标转速,重发只是保险,不会叠加)。
///
/// `bucket_mode` 决定抓完这一格球后的去向:真 → 转入追桶/放桶;假 → 原地松爪回追球。
fn advance_grab(robot: &mut RobotState, motor: &mut Motor, arm: &mut Arm, bucket_mode: bool) {
    let now = Instant::now();
    let cfg = config::get();

    match robot.grab_phase {
        GrabPhase::Idle => {}

        GrabPhase::Backoff => {
            // 后退脉冲必须按墙钟跑完:位移是硬输出,不能由帧节奏决定。
            backoff_pulse(motor, robot.backoff_ms);
            robot.backoff_stable = 0;
            robot.grab_phase = GrabPhase::BackoffSettle {
                until: Instant::now() + Duration::from_millis(BACKOFF_SETTLE_MS),
            };
        }

        GrabPhase::BackoffSettle { until } => {
            // 第14次修改:最短窗到期还不够,要等读数连续稳定(车真的停住了)再复判。
            if now < until || !backoff_settled(robot, now, until) {
                return;
            }
            // 车已静止:用这几帧观测到的 ema 复判距离。旧版这里直接进盲转,
            // 盲退位移就是抓取距离的变量。
            motor.hard_stop();
            let next = backoff_next(
                robot.gate.ema,
                robot.ball_clipped,
                &cfg,
                robot.backoff_retries,
            );
            let next = match next {
                // 停稳了却没看到球(最近一帧没有读数):不知道退到了哪儿,不盲抓。
                _ if robot.backoff_raw.is_none() => {
                    blackbox_log(&format!(
                        "[grab] backoff ball not seen (ema={:.3}) -> re-approach",
                        robot.gate.ema
                    ));
                    BackoffNext::Abort
                }
                // 退完了球心却不在对准列上:这时候下爪落点偏(12-19 晚视频:空爪落在球侧后 3~4cm),
                // 回追球由转向闭环重新对准,再按正常停车点抓。
                BackoffNext::Turn if robot.backoff_offcentre => {
                    blackbox_log(&format!(
                        "[grab] backoff off-centre (ema={:.3}) -> re-approach",
                        robot.gate.ema
                    ));
                    BackoffNext::Abort
                }
                other => other,
            };
            match next {
                BackoffNext::ReBackoff => {
                    robot.backoff_retries += 1;
                    // 没退够:下一发按倍数加长,退多少由停稳后的读数说了算。
                    robot.backoff_ms = ((robot.backoff_ms as f32 * BACKOFF_ESCALATE) as u64)
                        .clamp(20, BACKOFF_MAX_MS);
                    eprintln!(
                        "[grab] still too close (ema={:.3} clipped={}), backing up again {}/{}",
                        robot.gate.ema,
                        robot.ball_clipped,
                        robot.backoff_retries,
                        GRAB_BACKOFF_RETRY_MAX
                    );
                    robot.grab_phase = GrabPhase::Backoff;
                }
                BackoffNext::Turn => {
                    blackbox_log(&format!(
                        "[grab] backoff ok (ema={:.3} clipped={}) -> Turn",
                        robot.gate.ema, robot.ball_clipped
                    ));
                    robot.grab_phase = GrabPhase::Turn;
                }
                BackoffNext::Abort => {
                    // 退过头、未再看到球、或封顶仍贴脸:别硬抓,回追球重新逼近。
                    eprintln!(
                        "[grab] backoff gave up (ema={:.3} clipped={}) -> re-approach",
                        robot.gate.ema, robot.ball_clipped
                    );
                    blackbox_log(&format!(
                        "[grab] backoff abort (ema={:.3} clipped={}) -> re-approach",
                        robot.gate.ema, robot.ball_clipped
                    ));
                    robot.gate.reset();
                    robot.chase.reset();
                    robot.prev_engaged = false;
                    robot.prev_steer_phase = 0;
        robot.turn_stall_frames = 0;
                    robot.prev_hard_stop = false;
                    robot.grab_phase = GrabPhase::Idle;
                    robot.status = RobotStatus::ChaseTennis;
                    robot.steer_phase = SteerPhase::Straight;
                }
            }
        }

        GrabPhase::Turn => {
            // 盲转是开环的:转多少全看脉冲跑满多少毫秒,所以整段必须由墙钟定时。
            // 旧实现把"转 grab_turn_ms / 停 grab_turn_gap_ms"交给逐帧状态机推进,
            // 而帧周期(~60ms,相机卡顿时更久)直接量化了脉冲长度 —— 同一条命令
            // 有时只转半截、有时一股脑转过去,落爪位置跟着漂。
            // grab_turn_count = 0 时不转:视觉对准之后车再转 θ,爪子就偏离球心 L·sinθ。
            if cfg.grab.grab_turn_count > 0 {
                blind_turn_sequence(motor);
            }
            let pre_pulses = arm.read_all_pulses();
            blackbox_log(&format!(
                "[arm] pre_grab p0={:?} p1={:?} p2={:?}",
                pre_pulses.0, pre_pulses.1, pre_pulses.2
            ));
            if std::env::var_os("AKARS_PROBE_VOLT").is_some() {
                let pre_v = arm.probe_voltages();
                blackbox_log(&format!(
                    "[arm] pre_grab_volt s0={:?} s1={:?} s2={:?}",
                    pre_v.0, pre_v.1, pre_v.2
                ));
            }
            // arm.grab() 阻塞执行抓取动作，结束时返回抬臂后读回的夹爪判定。
            let verdict = arm.grab();
            blackbox_log(&format!("[arm] grab verdict={verdict:?}"));
            // 上面两段都是阻塞的,`now` 已过期,收尾计时从当前重新起算;持球时立刻左转找红桶。
            finish_grab_with_motor(robot, Instant::now(), bucket_mode, verdict, motor);
        }

        GrabPhase::Closing { until } => {
            if now < until {
                return;
            }
            // 先回初始位置并张爪。等待至少 grab_home_ms（实车 850ms），避免空爪重追时
            // 机械臂 1000ms 还没收回到位，车就提前冲上去二次犹豫。
            arm.grab_pos();
            let wait_ms = cfg.grab.grab_release_ms.max(cfg.grab.grab_home_ms.min(500));
            robot.grab_phase = GrabPhase::Releasing {
                until: now + Duration::from_millis(wait_ms),
            };
        }

        GrabPhase::Releasing { until } => {
            if now < until {
                return;
            }
            // 爪子在上一步已经张开,这里是幂等重发,确保夹爪确实松开。
            arm.release();
            robot.grab_phase = GrabPhase::Homing {
                until: now + Duration::from_millis(cfg.grab.grab_home_ms),
            };
        }

        GrabPhase::Homing { until } => {
            if now < until {
                return;
            }
            eprintln!("[grab] ball released, resuming chase");
            robot.grab_phase = GrabPhase::Idle;
            robot.status = RobotStatus::ChaseTennis;
            robot.gate.reset();
            robot.chase.reset();
            robot.prev_engaged = false;
            robot.prev_steer_phase = 0;
        robot.turn_stall_frames = 0;
            robot.prev_hard_stop = false;
            robot.miss_count = 0;
        }
    }
}

/// 抓取盲转阶段左右轮的目标转速:方向直接由 `[grab] grab_turn_direction` 给出,
/// `Left` 为左轮回退、右轮前进(前-后/后-前),`Right` 镜像成左轮前进、右轮回退。
/// 不叠加底盘接线极性(那是追球/搜索的事)。
fn grab_turn_wheels(speed: i32, direction: config::GrabTurnDirection) -> (i32, i32) {
    match direction {
        config::GrabTurnDirection::Right => (speed, -speed),
        config::GrabTurnDirection::Left => (-speed, speed),
    }
}

/// 盲转微调的一步:按当前方向转 `ms`,或者静置 `ms` 等惯性停稳。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TurnStep {
    Drive(u64),
    Settle(u64),
}

/// 盲转微调的时间表。纯数据,单元测试直接钉住段序与时长。
///
/// 每段都是固定时长,而不是"转到看不见球为止"之类的闭环:只有爪子与相机之间确有
/// 装配常量偏心时才该用它(偏心量 L·sinθ 对得上才成立);`grab_turn_count = 0` 表示不转。
fn blind_turn_plan(cfg: &config::Config) -> Vec<TurnStep> {
    let turns = cfg.grab.grab_turn_count.max(0);
    let mut plan = Vec::with_capacity(turns as usize * 2);
    for i in 0..turns {
        if i > 0 {
            plan.push(TurnStep::Settle(cfg.grab.grab_turn_gap_ms));
        }
        plan.push(TurnStep::Drive(cfg.grab.grab_turn_ms));
    }
    plan.push(TurnStep::Settle(cfg.grab.grab_turn_gap_ms));
    plan
}

/// 按墙钟驱动一段,期间按固定节奏重发目标速度。结束点由 deadline 决定,
/// 而不是"下一次调用时再判断"——脉冲长度因此与主循环帧节奏无关。
pub(crate) fn drive_for(motor: &mut Motor, left: i32, right: i32, ms: u64) {
    let deadline = Instant::now() + Duration::from_millis(ms);
    loop {
        motor.drive(left, right);
        let now = Instant::now();
        if now >= deadline {
            return;
        }
        thread::sleep((deadline - now).min(Duration::from_millis(BLIND_TURN_RESEND_MS)));
    }
}

/// 执行整段盲转微调。每段结束主动 brake 而不是 standby 滑行:滑行会把上一段的
/// 残余角动量带进下一段,每段实际转量就随"上一段结束时轮子转多快"漂。
fn blind_turn_sequence(motor: &mut Motor) {
    let cfg = config::get();
    let (left, right) = grab_turn_wheels(cfg.grab.grab_turn_speed, cfg.grab.grab_turn_direction);
    for step in blind_turn_plan(&cfg) {
        match step {
            TurnStep::Drive(ms) => {
                drive_for(motor, left, right, ms);
                motor.hard_stop();
            }
            TurnStep::Settle(ms) => thread::sleep(Duration::from_millis(ms)),
        }
    }
}

/// 基础中心死区按帧宽缩放(保留给既有单元测试;实战路径走 `proximity_center_margin_in`)。
#[cfg(test)]
fn scaled_center_margin(image_w: i32) -> i32 {
    let chassis = config::get().chassis;
    ((chassis.center_margin as f32) * image_w as f32 / chassis.reference_frame_width)
        .round()
        .max(1.0) as i32
}

#[cfg(test)]
fn proximity_center_margin(image_w: i32, area_ratio: f32) -> i32 {
    proximity_center_margin_in(image_w, area_ratio, &config::get().chassis)
}

fn proximity_center_margin_in(
    image_w: i32,
    area_ratio: f32,
    chassis: &config::ChassisConfig,
) -> i32 {
    let base = scaled_px_in(chassis.center_margin, image_w, chassis) as f32;
    (base * (1.0 + chassis.margin_proximity_gain * area_ratio.max(0.0)))
        .round()
        .max(1.0) as i32
}

fn sleep_us(us: u64) {
    thread::sleep(Duration::from_micros(us));
}

#[cfg(test)]
mod tests {
    use super::{
        BackoffNext, AIM_LATENCY_MS, AIM_MAX_MS, AIM_MAX_PULSES, AIM_MIN_MS, AIM_STALL_STEP,
        AIM_TIMEOUT_MS, AIM_TIGHT_PX, BACKOFF_ESCALATE, BACKOFF_MAX_MS, BACKOFF_SETTLE_MAX_MS,
        BACKOFF_STABLE_FRAMES, CHASE_SPEED_FAR, CHASE_SPEED_MID, CHASE_SPEED_NEAR,
        CORRECT_SETTLE_MS, GATE_LEAD_MAX_SPEED, GRAB_AREA, GRAB_BACKOFF_RETRY_MAX, GRAB_STOP_AREA,
        NEAR_PULSE_MAX_MS, NEAR_PULSE_MIN_MS, RETURN_BALL_STOP_M, RETURN_JUMP_LEAD_DEG,
        GrabGate, GrabPhase, LANE_BREAK_PX,
        ReturnMemory, RobotState, RobotStatus, SPEED_RECENT_TTL_MS, ScanSearch, SteerPhase,
        TURN_INPLACE_AREA, TURN_PULSE_GAIN_MS, TURN_PULSE_MAX_MS, TURN_PULSE_MIN_MS,
        TURN_PULSE_SPEED, TURN_PULSE_SPEED_DIFF, TurnStep, track_real_speed, advance_grab,
        advance_steer_phase, approach_speed, backoff_next, ball_bottom_clipped, ball_sighting,
        blind_turn_plan, blind_turn_sequence, brake_scale, copy_file_synced, fine_aim_step,
        finish_grab, grab_hold, grab_turn_wheels, is_target_switch, near_pulse_ms,
        proximity_center_margin, pulse_ms, scan_wheels, scaled_center_margin, scaled_px,
        servo_step_with_lon, smooth_turn_amplitude, steer_turn, straight_forward,
        stuck_watch_check, turn_amplitude, turn_forward_bias, wrap_deg, FineAim,
    };
    use crate::arm::{Arm, GrabVerdict};
    use crate::config::{self, GrabTurnDirection};
    use crate::detector::{Box2d, Detection};
    use crate::motor::Motor;
    use std::time::{Duration, Instant};

    const W: i32 = 640;

    /// 推进一帧转向阶段(无历史偏差)。
    fn step(robot: &mut RobotState, offset: i32, area_ratio: f32, now: Instant) {
        advance_steer_phase(robot, offset, None, W, area_ratio, now);
    }

    #[test]
    fn scales_center_margin() {
        assert_eq!(scaled_center_margin(640), 50);
        assert_eq!(scaled_center_margin(320), 25);
    }

    #[test]
    fn margin_widens_with_proximity() {
        // Far away (tiny ball) stays near the base margin.
        assert_eq!(proximity_center_margin(640, 0.0), 50);
        // Close up (big ball) widens the dead zone to stop hunting.
        assert!(proximity_center_margin(640, 0.4) > scaled_center_margin(640));
    }

    #[test]
    fn scales_pixel_thresholds_with_frame_width() {
        assert_eq!(scaled_px(LANE_BREAK_PX, 640), LANE_BREAK_PX);
        assert_eq!(scaled_px(LANE_BREAK_PX, 320), LANE_BREAK_PX / 2);
    }

    #[test]
    fn small_drift_never_starts_a_correction() {
        // 车道内的偏差(含检测抖动)一律不修正 —— 这是不"摇头"的第一道保证。
        let now = Instant::now();
        let mut robot = RobotState::default();
        step(&mut robot, 0, 0.05, now);
        step(&mut robot, LANE_BREAK_PX / 2, 0.05, now);
        step(&mut robot, -LANE_BREAK_PX, 0.05, now);
        assert!(matches!(robot.steer_phase, SteerPhase::Straight));
    }

    #[test]
    fn drifting_out_starts_a_pulse_towards_the_ball() {
        let now = Instant::now();
        let mut robot = RobotState::default();
        step(&mut robot, -LANE_BREAK_PX - 1, 0.05, now);
        match robot.steer_phase {
            SteerPhase::Correcting { dir, .. } => assert_eq!(dir, -1, "球在左 → 左转"),
            other => panic!("expected Correcting, got {other:?}"),
        }

        let mut robot = RobotState::default();
        step(&mut robot, LANE_BREAK_PX + 1, 0.05, now);
        match robot.steer_phase {
            SteerPhase::Correcting { dir, .. } => assert_eq!(dir, 1, "球在右 → 右转"),
            other => panic!("expected Correcting, got {other:?}"),
        }
    }

    #[test]
    fn pulse_ends_then_settles_then_straightens() {
        let now = Instant::now();
        let mut robot = RobotState::default();
        step(&mut robot, 300, 0.05, now);
        let SteerPhase::Correcting { until, .. } = robot.steer_phase else {
            panic!("expected Correcting");
        };

        // 脉冲未到点:继续修,不能中途改主意。
        step(&mut robot, 300, 0.05, now + Duration::from_millis(1));
        assert!(matches!(robot.steer_phase, SteerPhase::Correcting { .. }));

        // 到点 → 静置(这段时间只走直线,等惯性停稳)。
        step(&mut robot, 300, 0.05, until);
        let SteerPhase::Settling {
            until: settle_until,
        } = robot.steer_phase
        else {
            panic!("expected Settling, got {:?}", robot.steer_phase);
        };
        assert_eq!(
            settle_until - until,
            Duration::from_millis(CORRECT_SETTLE_MS)
        );

        // 静置中即使偏差还很大也不修 —— 这就是相位裕度,防止边转边测导致左右摆。
        step(&mut robot, 300, 0.05, until + Duration::from_millis(1));
        assert!(matches!(robot.steer_phase, SteerPhase::Settling { .. }));

        // 静置结束 → 回到直线段(下一帧再决定要不要补一枪)。
        step(&mut robot, 300, 0.05, settle_until);
        assert!(matches!(robot.steer_phase, SteerPhase::Straight));
    }

    #[test]
    fn pulse_ends_early_when_braked_or_overshot() {
        // 预测刹车说"下一帧就要过线了" → 立刻收,别转满。
        let now = Instant::now();
        let mut robot = RobotState::default();
        robot.steer_phase = SteerPhase::Correcting {
            until: now + Duration::from_millis(250),
            dir: 1,
        };
        // 上一帧偏差 300、这一帧 100(travel 200 ≥ room 100)→ 刹车到 0 → 结束脉冲。
        advance_steer_phase(&mut robot, 100, Some(300), W, 0.05, now);
        assert!(matches!(robot.steer_phase, SteerPhase::Settling { .. }));

        // 偏差翻号(转过头)→ 同样立刻收。
        let mut robot = RobotState::default();
        robot.steer_phase = SteerPhase::Correcting {
            until: now + Duration::from_millis(250),
            dir: 1,
        };
        advance_steer_phase(&mut robot, -40, Some(120), W, 0.05, now);
        assert!(matches!(robot.steer_phase, SteerPhase::Settling { .. }));
    }

    #[test]
    fn pulse_ms_is_proportional_and_clamped() {
        // 偏差越大脉冲越长。
        let small = pulse_ms(100, W, 0.0);
        let big = pulse_ms(300, W, 0.0);
        assert!(big > small);
        // 拉满半屏 = 增益值,且不超上限。
        assert_eq!(pulse_ms(1000, W, 0.0), TURN_PULSE_MAX_MS);
        assert!((pulse_ms(W / 2, W, 0.0) as f32 - TURN_PULSE_GAIN_MS).abs() < 1.0);
        // 下限:极小的偏差也不会短到"来不及克服静摩擦"。
        assert_eq!(pulse_ms(1, W, 0.0), TURN_PULSE_MIN_MS);
    }

    #[test]
    fn pulse_shrinks_near_the_ball() {
        // 同一个偏差,球越近(area 越大)脉冲越短 —— 近处画面的角速度更快,容易过冲。
        let far = pulse_ms(300, W, 0.0);
        let near = pulse_ms(300, W, 0.5);
        assert!(near < far);
    }

    #[test]
    fn brake_scale_eases_off_as_the_ball_arrives() {
        // travel = 100px/帧:还剩 200px(2 个行程)→ 继续转。
        assert_eq!(brake_scale(200, Some(300)), 1.0);
        // 只剩 100px(1 个行程)→ 收油,交给惯性。
        assert_eq!(brake_scale(100, Some(200)), 0.0);
        // 更少 → 仍是 0(不会反向)。
        assert_eq!(brake_scale(40, Some(200)), 0.0);
        // 两者之间线性过渡。
        let mid = brake_scale(150, Some(250)); // travel 100, room 150
        assert!(mid > 0.0 && mid < 1.0);
    }

    #[test]
    fn brake_scale_needs_two_consecutive_sightings() {
        // 上一帧没看到球 → 没有可靠行程量,不刹车。
        assert_eq!(brake_scale(100, None), 1.0);
        // 偏差在变大(还没转起来 / 被前进带来的方位变化抵消)→ 不刹车。
        assert_eq!(brake_scale(120, Some(60)), 1.0);
    }

    #[test]
    fn brake_engages_earlier_when_turning_faster() {
        // 同一个剩余偏差,慢转(行程小)不刹车、快转(行程大)已经该停了 —— 远处转得快,
        // 于是自动更早收油,不用为远近各调一套参数。
        let slow = brake_scale(100, Some(110)); // travel 10
        let fast = brake_scale(100, Some(200)); // travel 100
        assert_eq!(slow, 1.0);
        assert_eq!(fast, 0.0);
    }

    #[test]
    fn turn_pulse_keeps_forward_bias_far_away() {
        // 远处:边走边修,前进分量照给 —— 两轮同向,只是快慢不同。
        assert_eq!(turn_forward_bias(CHASE_SPEED_FAR, 0.10), CHASE_SPEED_FAR);
        assert_eq!(
            turn_forward_bias(CHASE_SPEED_MID, TURN_INPLACE_AREA - 0.01),
            CHASE_SPEED_MID
        );
    }

    #[test]
    fn turn_pulse_turns_in_place_from_the_threshold_on() {
        // 0.2 起(含 0.2~0.4 整段)丢掉前进分量 → 两轮等幅反向 = 原地转。
        for area in [TURN_INPLACE_AREA, 0.25, 0.30, 0.35, GRAB_AREA] {
            let bias = turn_forward_bias(approach_speed(area), area);
            assert_eq!(bias, 0, "area={area} 应该原地转");
            assert_eq!(
                (bias + TURN_PULSE_SPEED, bias - TURN_PULSE_SPEED),
                (TURN_PULSE_SPEED, -TURN_PULSE_SPEED)
            );
        }
    }

    #[test]
    fn differential_turn_is_gentler_than_in_place() {
        // 差速段(远处)单独用小一档幅值,原地转那档不受影响。
        assert_eq!(turn_amplitude(0.10), TURN_PULSE_SPEED_DIFF);
        assert_eq!(
            turn_amplitude(TURN_INPLACE_AREA - 0.01),
            TURN_PULSE_SPEED_DIFF
        );
        assert_eq!(turn_amplitude(TURN_INPLACE_AREA), TURN_PULSE_SPEED);
        assert_eq!(turn_amplitude(0.30), TURN_PULSE_SPEED);
        assert!(
            TURN_PULSE_SPEED_DIFF < TURN_PULSE_SPEED,
            "差速段要比原地转轻"
        );
        assert!(TURN_PULSE_SPEED_DIFF > 0);
    }

    #[test]
    fn differential_turn_keeps_both_wheels_rolling_forward() {
        // 差速段的整个意义就是两轮同向滚动(不靠静摩擦硬顶),幅值不能大到让内轮反转。
        for area in [0.0, 0.10, 0.15, 0.19] {
            let forward = approach_speed(area);
            let bias = turn_forward_bias(forward, area);
            let turn = turn_amplitude(area);
            assert!(bias - turn > 0, "area={area} 内轮反转了:{bias} - {turn}");
            assert!(bias + turn > 0);
        }
    }

    #[test]
    fn in_place_turn_does_not_slow_the_rotation() {
        // 原地转和带前进分量的差速转,两轮之差同为 2×turn —— 角速度一样,少的只是前冲。
        let area = 0.25;
        let bias = turn_forward_bias(approach_speed(area), area);
        let (l, r) = (bias + TURN_PULSE_SPEED, bias - TURN_PULSE_SPEED);
        assert_eq!(l - r, 2 * TURN_PULSE_SPEED);
        assert_eq!(l + r, 0, "原地转:两轮等幅反向,没有净前进");
        // 阈值必须落在抓取距离之内,否则"近了原地转"永远不会发生。
        assert!(TURN_INPLACE_AREA < GRAB_AREA);
    }

    /// `arm.grab()` 之后的收尾:进入 Closing,再由 Closing→Releasing→Homing 把球放开
    /// 并回到追球。这条链路是"抓完回到初始位置后放开,然后继续抓"的唯一实现。
    #[test]
    fn grab_tail_goes_home_then_releases() {
        let mut robot = RobotState::default();
        let now = Instant::now();
        finish_grab(&mut robot, now, false, GrabVerdict::Held { pulse: 1200 });

        // 不松爪、也不停在 Idle:先走归位/放开的三段。
        assert!(matches!(robot.grab_phase, GrabPhase::Closing { .. }));
    }

    /// 桶流程开启时,抓完最后一格不原地松爪:球保持在手上,直接交接给追桶状态机。
    #[test]
    fn finish_grab_hands_off_to_bucket_when_enabled() {
        let mut robot = RobotState::default();
        finish_grab(
            &mut robot,
            Instant::now(),
            true,
            GrabVerdict::Held { pulse: 1200 },
        );
        // 不进 Closing/Releasing:抓取状态机复位,球夹着,交给桶流程。
        assert!(matches!(robot.grab_phase, GrabPhase::Idle));
        assert!(robot.bucket.is_active());
    }

    /// 空合(夹爪一路闭合到位):球没夹住,即使开了桶流程也不能去追桶 ——
    /// 得开爪归位后回追球,重新走一轮 追球 → 抓球。
    #[test]
    fn empty_claw_skips_the_bucket_and_rechases() {
        let mut robot = RobotState {
            status: RobotStatus::GrabTennis,
            gate: GrabGate {
                ema: 0.5,
                engaged: true,
                since: Some(Instant::now()),
            },
            ..RobotState::default()
        };
        let (mut motor, mut arm) = (Motor::mock(), Arm::mock());
        finish_grab(
            &mut robot,
            Instant::now(),
            true,
            GrabVerdict::Missed { pulse: 790 },
        );

        assert!(!robot.bucket.is_active(), "空合不能进桶流程");
        assert!(
            matches!(robot.grab_phase, GrabPhase::Closing { .. }),
            "应走开爪归位的收尾"
        );
        assert!(!robot.gate.engaged && robot.gate.since.is_none(), "门控应复位");

        // 收尾三段推完后必须回到追球,而不是停住。
        for phase in [
            GrabPhase::Closing {
                until: Instant::now() - Duration::from_millis(1),
            },
            GrabPhase::Releasing {
                until: Instant::now() - Duration::from_millis(1),
            },
            GrabPhase::Homing {
                until: Instant::now() - Duration::from_millis(1),
            },
        ] {
            robot.grab_phase = phase;
            advance_grab(&mut robot, &mut motor, &mut arm, true);
        }
        assert!(matches!(robot.grab_phase, GrabPhase::Idle));
        assert!(matches!(robot.status, RobotStatus::ChaseTennis));
        assert!(!robot.bucket.is_active());
    }

    /// 收尾三段走完必须回到追球状态 —— 否则抓一次就停机,不再抓下一个球。
    #[test]
    fn grab_release_tail_resumes_chase() {
        let mut robot = RobotState {
            status: RobotStatus::GrabTennis,
            miss_count: 5,
            // 残留的确认态:门控已 engage 且驻留计时已起头。
            gate: GrabGate {
                ema: 0.5,
                engaged: true,
                since: Some(Instant::now()),
            },
            ..RobotState::default()
        };
        let (mut motor, mut arm) = (Motor::mock(), Arm::mock());

        // 每个阶段都把 until 设成已过期,一次调用推进一步。
        robot.grab_phase = GrabPhase::Closing {
            until: Instant::now() - Duration::from_millis(1),
        };
        advance_grab(&mut robot, &mut motor, &mut arm, false);
        assert!(matches!(robot.grab_phase, GrabPhase::Releasing { .. }));

        robot.grab_phase = GrabPhase::Releasing {
            until: Instant::now() - Duration::from_millis(1),
        };
        advance_grab(&mut robot, &mut motor, &mut arm, false);
        assert!(matches!(robot.grab_phase, GrabPhase::Homing { .. }));

        robot.grab_phase = GrabPhase::Homing {
            until: Instant::now() - Duration::from_millis(1),
        };
        advance_grab(&mut robot, &mut motor, &mut arm, false);

        assert!(
            matches!(robot.grab_phase, GrabPhase::Idle),
            "应回到空闲,准备抓下一个球"
        );
        assert!(
            matches!(robot.status, RobotStatus::ChaseTennis),
            "应恢复追球"
        );
        assert_eq!(robot.miss_count, 0);
        assert!(
            !robot.gate.engaged && robot.gate.since.is_none() && robot.gate.ema == 0.0,
            "门控应整体复位,带新球重新计时/滤波"
        );
    }

    /// 后退脉冲一次调用跑满配置时长,然后进入静止观测窗 —— 退多少只由
    /// `grab_backoff_ms` 决定。旧实现单次调用只驱动 0ms、停在 Backoff 等下一帧,
    /// 帧一卡就多退一段(现场表现为"偶尔大幅后退")。
    #[test]
    fn backoff_pulse_runs_whole_duration_in_one_call() {
        let cfg = config::Config::default();
        let mut robot = RobotState {
            grab_phase: GrabPhase::Backoff,
            backoff_ms: cfg.grab.grab_backoff_ms,
            status: RobotStatus::GrabTennis,
            ..RobotState::default()
        };
        let (mut motor, mut arm) = (Motor::mock(), Arm::mock());
        let start = Instant::now();
        advance_grab(&mut robot, &mut motor, &mut arm, false);
        assert!(
            start.elapsed() >= Duration::from_millis(cfg.grab.grab_backoff_ms),
            "一次调用应把后退脉冲跑满,实际 {:?}",
            start.elapsed()
        );
        assert!(
            matches!(robot.grab_phase, GrabPhase::BackoffSettle { .. }),
            "退完先进观测窗,不该同一帧就去复判"
        );
    }

    /// 观测窗内不推进(车静止,只累积新读数);到期且读数连续稳定才按 ema 复判。
    #[test]
    fn backoff_settle_waits_for_fresh_frames_then_rejudges() {
        let cfg = config::Config::default();
        let (mut motor, mut arm) = (Motor::mock(), Arm::mock());
        let band = (cfg.grab.grab_area + cfg.grab.grab_area_max) / 2.0;

        let mut waiting = RobotState {
            grab_phase: GrabPhase::BackoffSettle {
                until: Instant::now() + Duration::from_secs(60),
            },
            gate: GrabGate {
                ema: band,
                ..GrabGate::default()
            },
            backoff_raw: Some(band),
            backoff_raw_prev: Some(band),
            backoff_stable: BACKOFF_STABLE_FRAMES,
            ..RobotState::default()
        };
        advance_grab(&mut waiting, &mut motor, &mut arm, false);
        assert!(
            matches!(waiting.grab_phase, GrabPhase::BackoffSettle { .. }),
            "观测窗未到期不该推进"
        );

        let mut expired = RobotState {
            grab_phase: GrabPhase::BackoffSettle {
                until: Instant::now() - Duration::from_millis(1),
            },
            gate: GrabGate {
                ema: band,
                ..GrabGate::default()
            },
            backoff_raw: Some(band),
            backoff_raw_prev: Some(band),
            ..RobotState::default()
        };
        advance_grab(&mut expired, &mut motor, &mut arm, false);
        assert!(
            matches!(expired.grab_phase, GrabPhase::BackoffSettle { .. }),
            "窗到期但读数还没连续稳定(车还在倒滑)不该复判"
        );
        advance_grab(&mut expired, &mut motor, &mut arm, false);
        assert!(
            matches!(expired.grab_phase, GrabPhase::Turn),
            "读数稳定后落在可抓带内应进盲转"
        );
    }

    /// 第14次修改:读数还在变就不复判;一直变也不能无限等,最长窗到期按现有读数硬判。
    #[test]
    fn backoff_settle_needs_a_stable_reading_but_not_forever() {
        let (mut motor, mut arm) = (Motor::mock(), Arm::mock());
        let base = Instant::now();
        let mut robot = RobotState {
            grab_phase: GrabPhase::BackoffSettle {
                until: base - Duration::from_millis(1),
            },
            gate: GrabGate {
                ema: 0.46,
                ..GrabGate::default()
            },
            backoff_raw: Some(0.40),
            backoff_raw_prev: Some(0.45),
            ..RobotState::default()
        };
        advance_grab(&mut robot, &mut motor, &mut arm, false);
        assert!(
            matches!(robot.grab_phase, GrabPhase::BackoffSettle { .. }),
            "面积一帧掉了 0.05:车还在倒滑,不能下爪"
        );
        assert_eq!(robot.backoff_stable, 0);
        // 连续两帧不动才算停稳。
        robot.backoff_raw_prev = robot.backoff_raw;
        advance_grab(&mut robot, &mut motor, &mut arm, false);
        assert!(matches!(robot.grab_phase, GrabPhase::BackoffSettle { .. }));
        advance_grab(&mut robot, &mut motor, &mut arm, false);
        assert!(
            matches!(robot.grab_phase, GrabPhase::Turn),
            "读数连续稳定:按 ema 复判,落在带内应下爪"
        );

        let mut drifting = RobotState {
            grab_phase: GrabPhase::BackoffSettle {
                until: base - Duration::from_millis(BACKOFF_SETTLE_MAX_MS + 50),
            },
            gate: GrabGate {
                ema: 0.46,
                ..GrabGate::default()
            },
            backoff_raw: Some(0.40),
            backoff_raw_prev: Some(0.45),
            ..RobotState::default()
        };
        advance_grab(&mut drifting, &mut motor, &mut arm, false);
        assert!(
            matches!(drifting.grab_phase, GrabPhase::Turn),
            "最长窗已过:按现有读数硬判,不能无限等"
        );
    }

    /// 第14次修改:退到带内但球心不在对准列上,不在这里下爪(落点偏),回追球重新对准。
    #[test]
    fn backoff_landing_off_centre_re_approaches_instead_of_grabbing() {
        let (mut motor, mut arm) = (Motor::mock(), Arm::mock());
        let mut robot = RobotState {
            grab_phase: GrabPhase::BackoffSettle {
                until: Instant::now() - Duration::from_millis(1),
            },
            gate: GrabGate {
                ema: 0.46,
                engaged: true,
                ..GrabGate::default()
            },
            backoff_raw: Some(0.46),
            backoff_raw_prev: Some(0.46),
            backoff_stable: BACKOFF_STABLE_FRAMES - 1,
            backoff_offcentre: true,
            ..RobotState::default()
        };
        advance_grab(&mut robot, &mut motor, &mut arm, false);
        assert!(
            matches!(robot.grab_phase, GrabPhase::Idle),
            "球心偏离对准列:应回到追球,不该进盲转"
        );
        assert!(!robot.gate.engaged, "回追球前门控应复位");
    }

    /// 第14次修改:没退够时下一发脉冲按倍数加长,封顶 `BACKOFF_MAX_MS`;重试用尽仍贴脸就放弃。
    #[test]
    fn backoff_pulse_grows_while_still_too_close() {
        let cfg = config::Config::default();
        let (mut motor, mut arm) = (Motor::mock(), Arm::mock());
        let too_close = cfg.grab.grab_area_max + 0.08;
        let mut robot = RobotState {
            grab_phase: GrabPhase::BackoffSettle {
                until: Instant::now() - Duration::from_millis(1),
            },
            gate: GrabGate {
                ema: too_close,
                engaged: true,
                ..GrabGate::default()
            },
            backoff_raw: Some(too_close),
            backoff_raw_prev: Some(too_close),
            backoff_stable: BACKOFF_STABLE_FRAMES - 1,
            backoff_ms: cfg.grab.grab_backoff_ms.max(20),
            ..RobotState::default()
        };
        let first = robot.backoff_ms;
        advance_grab(&mut robot, &mut motor, &mut arm, false);
        assert!(
            matches!(robot.grab_phase, GrabPhase::Backoff),
            "停稳后仍太近:再退一发"
        );
        let second = ((first as f32 * BACKOFF_ESCALATE) as u64).clamp(20, BACKOFF_MAX_MS);
        assert_eq!(robot.backoff_ms, second, "第二发按倍数加长");
        // 跑完这一发(真实脉冲,桩电机)后再次复判:仍太近 → 第三发更长,重试用尽后放弃。
        advance_grab(&mut robot, &mut motor, &mut arm, false);
        assert!(matches!(robot.grab_phase, GrabPhase::BackoffSettle { .. }));
        robot.grab_phase = GrabPhase::BackoffSettle {
            until: Instant::now() - Duration::from_millis(1),
        };
        robot.backoff_stable = BACKOFF_STABLE_FRAMES - 1;
        advance_grab(&mut robot, &mut motor, &mut arm, false);
        let third = ((second as f32 * BACKOFF_ESCALATE) as u64).clamp(20, BACKOFF_MAX_MS);
        assert_eq!(robot.backoff_ms, third);
        assert_eq!(robot.backoff_retries, GRAB_BACKOFF_RETRY_MAX);
        advance_grab(&mut robot, &mut motor, &mut arm, false);
        robot.grab_phase = GrabPhase::BackoffSettle {
            until: Instant::now() - Duration::from_millis(1),
        };
        robot.backoff_stable = BACKOFF_STABLE_FRAMES - 1;
        advance_grab(&mut robot, &mut motor, &mut arm, false);
        assert!(
            matches!(robot.grab_phase, GrabPhase::Idle),
            "重试用尽仍贴脸:放弃本次抓取,回追球重新逼近"
        );
    }

    /// 第14次修改:两帧斜率法的"真实速度"只记正向逼近、超时作废;近距爬行段的预测滑停点取它和
    /// 观测器速度的大者 —— 粘-滑打滑瞬间观测器只报一半。
    #[test]
    fn stop_point_prediction_uses_the_recent_real_speed() {
        let cfg = board_cfg();
        let t0 = Instant::now();
        let dt = Duration::from_millis(40);
        // 40ms 一帧靠近:两帧走了 12mm → 斜率 0.15m/s,而观测器速度只有 0.02(粘-滑打滑的典型读数)。
        let mut robot = RobotState::default();
        let obs_a = obs_at(0.130, 0.02);
        let obs_b = obs_at(0.124, 0.02);
        let obs_c = obs_at(0.118, 0.02);
        track_real_speed(&mut robot, &obs_a, t0);
        let _ = grab_hold(&mut robot, &obs_a, 320, 640, t0, &cfg);
        track_real_speed(&mut robot, &obs_b, t0 + dt);
        let _ = grab_hold(&mut robot, &obs_b, 320, 640, t0 + dt, &cfg);
        assert!(!robot.gate.engaged, "斜率要两帧间隔才形成,这时还没进线");
        track_real_speed(&mut robot, &obs_c, t0 + 2 * dt);
        assert_eq!(robot.speed_recent, GATE_LEAD_MAX_SPEED);
        let _ = grab_hold(&mut robot, &obs_c, 320, 640, t0 + 2 * dt, &cfg);
        assert!(
            robot.gate.engaged,
            "打滑中按真实速度预测滑行:再滑 ~1.8cm 才停,现在就该进线停车"
        );

        // 对照:不看斜率(旧行为)同一位置不进线 —— 这正是 51 次"太近"的来源。
        let mut old = RobotState::default();
        let _ = grab_hold(&mut old, &obs_c, 320, 640, t0, &cfg);
        assert!(!old.gate.engaged, "观测器 0.02m/s 预测滑行不到 7mm,离停车线还远");

        // 超时作废:0.3s 没再出现更快的斜率,就不继续按旧速度多扣滑行。
        track_real_speed(
            &mut robot,
            &obs_c,
            t0 + 2 * dt + Duration::from_millis(SPEED_RECENT_TTL_MS + 20),
        );
        assert_eq!(robot.speed_recent, 0.0);
    }

    /// 第14次修改:进线停稳后,球心离对准列不远就直接下爪;离得远先单发一小转,等车头真停住再量。
    /// 12-19 晚 36 次直接下爪,最终偏差 ≥36px 的 9 次空抓 7 次 —— 那时一扫进 ±92px 的居中门限就下爪。
    #[test]
    fn fine_aim_turns_a_little_before_grabbing_when_the_ball_is_off_the_claw_column() {
        let cfg = board_cfg();
        let t0 = Instant::now();
        let mut robot = RobotState::default();
        // 球在爪子那一列附近:不折腾,立刻下爪。
        robot.aim_prev = [Some(AIM_TIGHT_PX - 2), Some(AIM_TIGHT_PX)];
        assert_eq!(
            fine_aim_step(&mut robot, AIM_TIGHT_PX - 2, 640, 0.45, t0, &cfg),
            FineAim::Fire
        );
        // 偏了 67px(约 1.3cm)、车头已停住:朝球心(左)单发,时长按"球心每 ms 走 2px"反推 90%。
        robot.aim_prev = [Some(-67), Some(-66)];
        let amp = cfg.chassis.turn_pulse_speed.max(20);
        assert_eq!(
            fine_aim_step(&mut robot, -67, 640, 0.45, t0, &cfg),
            FineAim::Pulse {
                turn: -amp,
                ms: 30
            }
        );
        assert_eq!((robot.aim_pulses, robot.aim_ref, robot.aim_ms), (1, Some(-67), 30));
        // 脉冲之后车头还在转:只等,不重复发,上一发的参照留到能量的时候。
        robot.aim_prev = [Some(-50), Some(-67)];
        assert_eq!(
            fine_aim_step(&mut robot, -45, 640, 0.45, t0 + Duration::from_millis(200), &cfg),
            FineAim::Wait
        );
        assert_eq!(robot.aim_pulses, 1, "车头没停住不再发");
        assert_eq!(robot.aim_ref, Some(-67));
        // 停住了但还偏 45px:这一发实测 22px/30ms,按新增益加长,再发一发。
        robot.aim_prev = [Some(-45), Some(-45)];
        let gain = (22.0f32 / (30.0 + AIM_LATENCY_MS)).clamp(0.5, 5.0);
        let want = (45.0 * 0.9 / gain).clamp(AIM_MIN_MS as f32, AIM_MAX_MS as f32).round() as u64;
        assert_eq!(
            fine_aim_step(&mut robot, -45, 640, 0.45, t0 + Duration::from_millis(700), &cfg),
            FineAim::Pulse {
                turn: -amp,
                ms: want
            }
        );
        assert!((robot.aim_gain - gain).abs() < 1e-4, "按上一发实测增益修正时长");
        assert_eq!(robot.aim_pulses, 2);
        // 转进带内:下爪。
        robot.aim_prev = [Some(-12), Some(-12)];
        assert_eq!(
            fine_aim_step(&mut robot, -12, 640, 0.45, t0 + Duration::from_millis(1200), &cfg),
            FineAim::Fire
        );
    }

    /// 停稳后对准的兜底:次数或时间用完、球不在可抓带,都照旧交给下爪(由它判太近/停短),不会卡住。
    #[test]
    fn fine_aim_never_blocks_the_grab() {
        let cfg = board_cfg();
        let now = Instant::now();
        let mut robot = RobotState::default();
        robot.aim_prev = [Some(-67), Some(-67)];
        assert_eq!(
            fine_aim_step(&mut robot, -67, 640, 0.60, now, &cfg),
            FineAim::Fire,
            "太近:先后退,不在错误的距离上对准"
        );
        assert_eq!(
            fine_aim_step(&mut robot, -67, 640, 0.30, now, &cfg),
            FineAim::Fire,
            "停短:先回追"
        );
        robot.aim_pulses = AIM_MAX_PULSES;
        assert_eq!(
            fine_aim_step(&mut robot, -67, 640, 0.45, now, &cfg),
            FineAim::Fire,
            "发数用完照旧下爪"
        );
        robot.aim_pulses = 0;
        robot.aim_since = Some(now - Duration::from_millis(AIM_TIMEOUT_MS + 1));
        assert_eq!(
            fine_aim_step(&mut robot, -67, 640, 0.45, now, &cfg),
            FineAim::Fire,
            "时间用完照旧下爪"
        );
        // 读数一直在跳(车头没停 / 球被碰动):只等,到时限再照旧下爪。
        let mut jitter = RobotState::default();
        jitter.aim_prev = [Some(-67), Some(-5)];
        assert_eq!(
            fine_aim_step(&mut jitter, -67, 640, 0.45, now, &cfg),
            FineAim::Wait
        );
        assert_eq!(jitter.aim_pulses, 0, "车头没停住不发脉冲");
    }

    /// 转不动的自救:一发下去偏差没变 → 下一发转速加一档;转过头 → 按实测增益反推时长往回转。
    #[test]
    fn fine_aim_learns_the_pulse_and_boosts_when_stuck() {
        let cfg = board_cfg();
        let now = Instant::now();
        let amp = cfg.chassis.turn_pulse_speed.max(20);
        let mut robot = RobotState::default();
        robot.aim_prev = [Some(-90), Some(-90)];
        // 90 × 0.9 / 2 = 40.5ms。
        assert_eq!(
            fine_aim_step(&mut robot, -90, 640, 0.45, now, &cfg),
            FineAim::Pulse {
                turn: -amp,
                ms: 41
            }
        );
        // 车没动:偏差没变 → 下一发转速 +4,时长照旧按初值增益反推。
        robot.aim_prev = [Some(-90), Some(-90)];
        assert_eq!(
            fine_aim_step(&mut robot, -90, 640, 0.45, now, &cfg),
            FineAim::Pulse {
                turn: -(amp + AIM_STALL_STEP),
                ms: 41
            }
        );
        assert_eq!(robot.aim_boost, AIM_STALL_STEP);
        // 转过头到另一侧 +75(一共走了 165px):实测增益 165/(41+10),往回转的时长按它反推。
        robot.aim_prev = [Some(75), Some(75)];
        let gain = (165.0f32 / (41.0 + AIM_LATENCY_MS)).clamp(0.5, 5.0);
        let want = (75.0 * 0.9 / gain).clamp(AIM_MIN_MS as f32, AIM_MAX_MS as f32).round() as u64;
        assert_eq!(
            fine_aim_step(&mut robot, 75, 640, 0.45, now, &cfg),
            FineAim::Pulse {
                turn: amp + AIM_STALL_STEP - 2,
                ms: want
            }
        );
        assert!((robot.aim_gain - gain).abs() < 1e-4);
        assert_eq!(robot.aim_boost, AIM_STALL_STEP - 2, "转起来了,转速加成撤两档");
    }

    /// 第14次修改:近距原地转脉冲按墙钟跑完 —— 时长与偏差成正比,夹在 near_pulse_min/max_ms;
    /// 脉冲在这一帧就结束(进静置相位),不再被 ESP32 保持到下一帧。原先它实际通电一整个帧周期
    /// (调试模式 55~180ms),一发让球心走 60~350px,修 25~55px 的偏差必然过冲。
    #[test]
    fn near_inplace_pulses_run_on_the_wall_clock() {
        let chassis = &config::Config::default().chassis;
        let mut p = RobotState::default();
        p.steer_phase = SteerPhase::Correcting {
            until: Instant::now() + Duration::from_millis(200),
            dir: -1,
        };
        let amp = chassis.turn_pulse_speed;
        // 250 × 53/320 × (1-0.35) ≈ 27ms。
        assert_eq!(near_pulse_ms(&p, 0, -amp, amp, -53, W, 0.35, chassis), Some(27));
        assert_eq!(
            near_pulse_ms(&p, 0, -amp, amp, -20, W, 0.35, chassis),
            Some(NEAR_PULSE_MIN_MS),
            "偏差再小也不短于下限"
        );
        assert_eq!(near_pulse_ms(&p, 0, -amp, amp, -112, W, 0.20, chassis), Some(NEAR_PULSE_MAX_MS));
        assert_eq!(
            near_pulse_ms(&p, 0, -amp, amp, -228, W, 0.28, chassis),
            None,
            "大方位角对准仍由逐帧相位推进"
        );
        assert_eq!(
            near_pulse_ms(&p, 1, -amp, amp, -53, W, 0.35, chassis),
            None,
            "脉冲进行中的帧不重复起脉冲"
        );
        assert_eq!(
            near_pulse_ms(&p, 0, 20, 8, -53, W, 0.35, chassis),
            None,
            "行驶中的差速修正不走这条路"
        );

        let mut robot = RobotState::default();
        let motor = &mut Motor::mock();
        let lon = crate::chase::LongitudinalCmd {
            forward_cmd: 15,
            ..crate::chase::LongitudinalCmd::default()
        };
        let speed = config::get().chassis.turn_pulse_speed;
        let (l, r, hs) = servo_step_with_lon(-100, Some(-100), W, 0.35, false, lon, &mut robot, motor);
        assert_eq!((l, r, hs), (-speed, speed, false));
        assert!(
            matches!(robot.steer_phase, SteerPhase::Settling { .. }),
            "脉冲已按墙钟跑完:直接进静置相位"
        );
    }

    /// 盲转时间表:每段固定时长,段间静置,末尾留一段停稳再下爪。
    /// 旧实现把这套时序交给逐帧状态机推进,帧周期(~60ms,相机卡顿更久)
    /// 直接量化了脉冲长度 —— 同样的配置有时只转半截、有时一股脑转过去。
    #[test]
    fn blind_turn_plan_uses_fixed_duration_segments() {
        let cfg = config::Config::default();
        let plan = blind_turn_plan(&cfg);

        // 段序固定:转-停-转-停…-停。首段必须是转(否则先空等),末段必须是静置。
        assert_eq!(plan.first(), Some(&TurnStep::Drive(cfg.grab.grab_turn_ms)));
        assert_eq!(
            plan.last(),
            Some(&TurnStep::Settle(cfg.grab.grab_turn_gap_ms))
        );
        // 每段时长都取配置值,不掺任何"上一帧/下一帧"的量化。
        for step in &plan {
            match step {
                TurnStep::Drive(ms) => assert_eq!(*ms, cfg.grab.grab_turn_ms),
                TurnStep::Settle(ms) => assert_eq!(*ms, cfg.grab.grab_turn_gap_ms),
            }
        }
        // 有 count 次转就有 count 次停(段间 + 末尾各一次)。
        let count = cfg.grab.grab_turn_count.max(1) as usize;
        assert_eq!(plan.len(), count * 2);

        // 段数跟着 grab_turn_count 走。
        let mut more = cfg;
        more.grab.grab_turn_count = 4;
        assert_eq!(blind_turn_plan(&more).len(), 8);

        // 0 = 不盲转:时间表里不能再有任何一段 Drive(视觉对准之后车一动,爪子就偏离球心)。
        let mut zero = cfg;
        zero.grab.grab_turn_count = 0;
        assert!(
            blind_turn_plan(&zero)
                .iter()
                .all(|step| !matches!(step, TurnStep::Drive(_))),
            "grab_turn_count = 0 时不应再有转向段"
        );
        let mut negative = cfg;
        negative.grab.grab_turn_count = -3;
        assert!(blind_turn_plan(&negative).iter().all(|step| !matches!(step, TurnStep::Drive(_))));
    }

    /// 停稳才计驻留:居中但还在滑行时,过了驻留窗也不触发;停稳后重新计满才触发。
    /// 实测滑行中触发的抓取会再滑进 1~4cm,面积 ≥0.52 触发的 4 次全部空抓。
    #[test]
    fn grab_gate_waits_until_settled() {
        let cfg = gate_cfg();
        let t0 = Instant::now();
        let mut gate = GrabGate::default();
        gate.observe(0.35, &cfg);
        assert!(!gate.step(true, false, &cfg, t0));
        assert!(!gate.step(true, false, &cfg, t0 + Duration::from_millis(500)));
        assert!(gate.since.is_none(), "滑行期间不累计驻留");
        let settled_at = t0 + Duration::from_millis(600);
        assert!(!gate.step(true, true, &cfg, settled_at));
        assert!(gate.step(
            true,
            true,
            &cfg,
            settled_at + Duration::from_millis(cfg.grab.grab_confirm_ms)
        ));
    }

    /// 车头还在摆(原地转的余转带着球扫过画面)时不下爪:球虽在中线上,爪子正跟着车头横扫。
    #[test]
    fn grab_hold_waits_until_swing_stops() {
        let mut cfg = config::Config::default();
        cfg.grab.grab_confirm_ms = 50;
        let mut robot = RobotState::default();
        let obs = crate::chase::ChaseObservation {
            z_hat: 0.107,
            closing_speed: 0.0,
            area_ema: 0.45,
            ..crate::chase::ChaseObservation::default()
        };
        let t0 = Instant::now();
        // 球在中线两侧逐帧跳 50px(车头在转):够近、居中、车速为 0,也不能触发。
        let mut cx = 295;
        let _ = grab_hold(&mut robot, &obs, cx, W, t0, &cfg);
        for i in 0..8 {
            cx = 640 - cx;
            let hold = grab_hold(
                &mut robot,
                &obs,
                cx,
                W,
                t0 + Duration::from_millis(60 * (i + 1)),
                &cfg,
            );
            assert!(hold.centered && !hold.settled, "车头在摆,不算停稳(第 {i} 帧)");
            assert!(!hold.fired, "车头还在摆的时候不能下爪(第 {i} 帧)");
        }
        // 余转停住:偏差不再变化 → 停稳 → 驻留到点。
        cx = 640 - cx;
        let mut now = t0 + Duration::from_millis(60 * 9);
        let hold = grab_hold(&mut robot, &obs, cx, W, now, &cfg);
        assert!(!hold.settled, "刚停下的这一帧还带着上一帧的摆动");
        now += Duration::from_millis(60);
        let hold = grab_hold(&mut robot, &obs, cx, W, now, &cfg);
        assert!(hold.settled, "车头停住后应判停稳");
        assert!(!hold.fired, "驻留时间未到");
        now += Duration::from_millis(60);
        let hold = grab_hold(&mut robot, &obs, cx, W, now, &cfg);
        assert!(hold.fired, "车头停住后应下爪");
    }

    /// 原地转脉冲第一帧就是完整幅值。第 11 次修改的斜坡限速让 1 帧的短脉冲永远停在第一档
    /// (cmd 7 ≈ 17% PWM),低于原地转的起动门限 —— 实测三个空档共 48 秒每周期都发 L=-7 R=7,车不动。
    #[test]
    fn inplace_pulse_is_full_amplitude_from_first_frame() {
        let mut robot = RobotState::default();
        let motor = &mut Motor::mock();
        let lon = crate::chase::LongitudinalCmd {
            forward_cmd: 11,
            ..crate::chase::LongitudinalCmd::default()
        };
        // 球偏左 228px、已近(面积 0.28):左轮倒、右轮进,幅值 = turn_pulse_speed,没有前进分量。
        let (l, r, hs) =
            servo_step_with_lon(-228, Some(-228), W, 0.28, false, lon, &mut robot, motor);
        assert_eq!((l, r, hs), (-TURN_PULSE_SPEED, TURN_PULSE_SPEED, false));
        assert_eq!(robot.smooth_turn as i32, -TURN_PULSE_SPEED);
        // 方位角大时即使球还远(面积 0.05)也先原地转对准,不带着大幅值画弧。
        let mut far = RobotState::default();
        let (l, r, _) = servo_step_with_lon(200, Some(200), W, 0.05, false, lon, &mut far, motor);
        assert_eq!((l, r), (TURN_PULSE_SPEED, -TURN_PULSE_SPEED));
    }

    /// 原地转卡死加成跨脉冲保持:偏差不变就逐脉冲 +2,经过静置/直道不清零;偏差变了才衰减。
    #[test]
    fn pivot_stall_boost_persists_across_pulses() {
        let mut robot = RobotState::default();
        let motor = &mut Motor::mock();
        let lon = crate::chase::LongitudinalCmd::default();
        // 每次调用都把"上一帧相位"置为直道,等价于一个新脉冲的起点帧。
        fn pulse(robot: &mut RobotState, offset: i32, motor: &mut Motor) -> i32 {
            robot.prev_steer_phase = 0;
            let lon = crate::chase::LongitudinalCmd::default();
            let (l, _, _) =
                servo_step_with_lon(offset, Some(offset), W, 0.28, false, lon, robot, motor);
            l.abs()
        }
        assert_eq!(pulse(&mut robot, -228, motor), TURN_PULSE_SPEED, "首个脉冲不带加成");
        // 模拟脉冲之后的静置帧:不许把卡死计数清掉,也不许累加。
        robot.steer_phase = SteerPhase::Settling {
            until: Instant::now() + Duration::from_millis(50),
        };
        let _ = servo_step_with_lon(-228, Some(-228), W, 0.28, false, lon, &mut robot, motor);
        assert_eq!(robot.turn_stall_frames, 0, "静置帧不动卡死计数");
        robot.steer_phase = SteerPhase::Straight;
        assert_eq!(pulse(&mut robot, -228, motor), TURN_PULSE_SPEED + 2, "偏差没变 → 加成 +2");
        assert_eq!(pulse(&mut robot, -228, motor), TURN_PULSE_SPEED + 4);
        assert_eq!(robot.turn_stall_frames, 4);
        // 偏差变了 100px:转起来了,加成回落。逐成功脉冲 -2,与卡死时的 +2 对称:门限边缘的
        // 幅值"时动时不动"时,加成停在刚好稳定转得动的档位;一次就清零会让它反复从头爬。
        assert_eq!(
            pulse(&mut robot, -128, motor),
            TURN_PULSE_SPEED + 2,
            "转起来后加成回落一档"
        );
        assert_eq!(
            pulse(&mut robot, -28, motor),
            TURN_PULSE_SPEED,
            "连续转起来 → 回到基础幅值"
        );
    }

    /// 近距无进展看门狗:距离与偏差都不变,到时限判定卡死并复位状态;有进展或还远则不触发。
    #[test]
    fn stuck_watch_fires_only_without_progress() {
        let mut cfg = config::Config::default();
        cfg.chassis.stuck_timeout_ms = 1000;
        let t0 = Instant::now();
        let obs = crate::chase::ChaseObservation {
            z_hat: 0.135,
            closing_speed: 0.0,
            ..crate::chase::ChaseObservation::default()
        };
        let mut robot = RobotState::default();
        robot.chase.observe(0.28, 0.055, &cfg);
        for ms in [0u64, 300, 600, 900] {
            assert!(!stuck_watch_check(
                &mut robot,
                &obs,
                -228,
                t0 + Duration::from_millis(ms),
                &cfg
            ));
        }
        assert!(
            stuck_watch_check(&mut robot, &obs, -228, t0 + Duration::from_millis(1000), &cfg),
            "1 秒没有任何进展应判定卡死"
        );
        assert!(!robot.chase.is_initialized(), "卡死复位观测器,后退后重新量距");
        assert_eq!(robot.watch.recoveries, 1);

        // 偏差在缩小 = 原地转起来了,不算卡死。
        let mut robot = RobotState::default();
        robot.chase.observe(0.28, 0.055, &cfg);
        for (i, off) in [-228, -180, -130, -80].iter().enumerate() {
            assert!(!stuck_watch_check(
                &mut robot,
                &obs,
                *off,
                t0 + Duration::from_millis(900 * (i as u64 + 1)),
                &cfg
            ));
        }
        // 还远(z > stuck_watch_z)不看。
        let mut robot = RobotState::default();
        let far = crate::chase::ChaseObservation {
            z_hat: 0.60,
            ..obs
        };
        assert!(!stuck_watch_check(
            &mut robot,
            &far,
            -228,
            t0 + Duration::from_secs(30),
            &cfg
        ));
    }

    /// 整段盲转一次调用跑满全部计划时长 —— 脉冲长度由墙钟决定,
    /// 不随调用频次(帧节奏)伸缩。
    #[test]
    fn blind_turn_sequence_runs_whole_plan_in_one_call() {
        let cfg = config::Config::default();
        let turns = cfg.grab.grab_turn_count.max(1) as u64;
        let expected =
            Duration::from_millis(turns * (cfg.grab.grab_turn_ms + cfg.grab.grab_turn_gap_ms));
        let mut motor = Motor::mock();
        let start = Instant::now();
        blind_turn_sequence(&mut motor);
        assert!(
            start.elapsed() >= expected,
            "盲转必须一次性跑满 {expected:?},实际 {:?}",
            start.elapsed()
        );
    }

    /// RobotState 必须保持 Copy:主循环把它当值传递。
    #[test]
    fn robot_state_stays_copy() {
        fn assert_copy<T: Copy>() {}
        assert_copy::<RobotState>();
    }

    #[test]
    fn approach_speed_grades_with_distance() {
        // 远处保持全速、进入抓取距离归零，中间连续单调不增平滑减速。
        assert_eq!(approach_speed(0.05), CHASE_SPEED_FAR);
        assert_eq!(approach_speed(GRAB_AREA), 0);
        let mut prev = CHASE_SPEED_FAR;
        for step in 1..=40 {
            let area = step as f32 * 0.01;
            let spd = approach_speed(area);
            assert!(
                spd <= prev,
                "area={area:.2} 速度反升: prev={prev}, cur={spd}"
            );
            prev = spd;
        }
        assert!(approach_speed(0.20) <= CHASE_SPEED_FAR && approach_speed(0.20) >= CHASE_SPEED_NEAR);
        assert!(approach_speed(0.35) <= CHASE_SPEED_MID && approach_speed(0.35) >= CHASE_SPEED_NEAR);
        assert!(CHASE_SPEED_FAR > CHASE_SPEED_MID && CHASE_SPEED_MID > CHASE_SPEED_NEAR);
        // 最低档不能低于实测能推得动整车的量级(老 CHASE_SPEED = 20)。
        assert!(CHASE_SPEED_NEAR >= 20);
    }

    /// 抓取盲转方向把两轮目标镜像:`Left` 左转、`Right` 右转。
    #[test]
    fn grab_turn_direction_mirrors_wheels() {
        // Left:左轮回退、右轮前进 = 左转。
        assert_eq!(grab_turn_wheels(18, GrabTurnDirection::Left), (-18, 18));
        // Right:左右互换 = 右转。
        assert_eq!(grab_turn_wheels(18, GrabTurnDirection::Right), (18, -18));
        // 两种方向互为镜像,幅值不变(角速度大小不受方向影响)。
        let (l, r) = grab_turn_wheels(18, GrabTurnDirection::Left);
        let (rl, rr) = grab_turn_wheels(18, GrabTurnDirection::Right);
        assert_eq!((rl, rr), (r, l));
    }

    /// `[chassis] turn_reverse` 镜像所有闭环差的接线极性(追球/搜索/追桶,
    /// 见 `bucket.rs`);抓取盲转方向独立,由 `[grab] grab_turn_direction` 决定。
    #[test]
    fn turn_reverse_mirrors_closed_loops_not_blind_grab() {
        // 追球:球在左 (dir=-1)。默认极性不翻转 → 名义左转。
        assert_eq!(steer_turn(-1, TURN_PULSE_SPEED, 1), -TURN_PULSE_SPEED);
        // 通道反接 (polarity=-1) → 转向量镜像,经反接接线后物理仍朝球一侧。
        assert_eq!(steer_turn(-1, TURN_PULSE_SPEED, -1), TURN_PULSE_SPEED);
        // 幅值与极性无关,只改方向。
        assert_eq!(steer_turn(1, 12, -1).abs(), 12);
        // 抓取盲转不吃 turn_reverse:同一方向给出固定两轮目标,与极性开关无关。
        assert_eq!(grab_turn_wheels(18, GrabTurnDirection::Left), (-18, 18));
        assert_eq!(grab_turn_wheels(18, GrabTurnDirection::Right), (18, -18));
    }

    // ── 抓取门控:EMA + 滞回 + 时间窗 ────────────────────────────────

    /// 门控类测试的公共配置:触发线 0.30,带宽 10%(退出线 0.27),驻留 300ms。
    /// 不用全局默认值,免被常量调参带走。
    fn gate_cfg() -> config::Config {
        let mut cfg = config::Config::default();
        cfg.grab.grab_area = 0.30;
        cfg.grab.grab_area_max = 0.35;
        // 这组用例考的是滞回/驻留 mechanics:停车线就放在带下沿,进入即到线。
        cfg.grab.grab_stop_area = 0.30;
        cfg.grab.grab_hysteresis_frac = 0.1;
        cfg.grab.grab_confirm_ms = 300;
        cfg.grab.area_filter_alpha = 0.4;
        cfg
    }

    /// 面积在阈值线 ±0.01 交替抖动:旧的"连续 5 帧原始面积 ≥ grab_area"硬计数永远
    /// 被抖动帧清零、永不抓取;EMA+滞回+时间窗驻留仍能在驻留到点后触发。
    /// 这条对旧计数实现是必失败回归。
    #[test]
    fn grab_gate_hysteresis_survives_area_jitter() {
        let cfg = gate_cfg();
        let t0 = Instant::now();
        let mut gate = GrabGate::default();
        let mut fired = false;
        for i in 0..16u64 {
            let raw = if i % 2 == 0 { 0.29 } else { 0.31 };
            gate.observe(raw, &cfg);
            if gate.step(true, true, &cfg, t0 + Duration::from_millis(i * 50)) {
                fired = true;
                break;
            }
        }
        assert!(fired, "面积交替抖动不应无限复位驻留计时");
        assert!(gate.engaged);
    }

    /// 驻留窗按时间不按帧数:同一面积序列,10fps 与 20fps 的触发时刻相对首次
    /// engage 都是 300ms 墙钟(旧帧数计数在 10fps 要 500ms、20fps 只要 250ms)。
    #[test]
    fn grab_gate_dwell_is_time_not_frame_based() {
        let cfg = gate_cfg();
        let t0 = Instant::now();
        for step_ms in [100u64, 50] {
            let mut gate = GrabGate::default();
            let mut fired_at = None;
            for i in 0..12u64 {
                gate.observe(0.35, &cfg);
                if gate.step(true, true, &cfg, t0 + Duration::from_millis(i * step_ms)) {
                    fired_at = Some(i * step_ms);
                    break;
                }
            }
            assert_eq!(
                fired_at,
                Some(300),
                "step={step_ms}ms 都应在 engage 后 300ms 触发"
            );
        }
    }

    /// 滞回:ema 跌不过 `grab_area - band` 就不退出 engage;跌出带宽才退出并清计时。
    #[test]
    fn grab_gate_disengages_below_hysteresis_band() {
        let cfg = gate_cfg();
        let t0 = Instant::now();
        let mut gate = GrabGate::default();
        gate.observe(0.31, &cfg);
        gate.step(true, true, &cfg, t0);
        assert!(gate.engaged);
        // 带内回落(0.29 > 0.27):仍 engaged。
        gate.observe(0.29, &cfg);
        gate.step(true, true, &cfg, t0 + Duration::from_millis(100));
        assert!(gate.engaged, "阈值带内抖动靠滞回保持 engage");
        // 持续低于退出线:退出并清掉驻留计时。
        for i in 0..3 {
            gate.observe(0.10, &cfg);
            gate.step(true, true, &cfg, t0 + Duration::from_millis(200 + i * 50));
        }
        assert!(!gate.engaged, "ema 跌过 grab_area - band 应退出");
        assert!(gate.since.is_none(), "退出后驻留计时应清零");
    }

    /// 门控已 engage 但还没居中时,直线段应停止前进:原地转等居中,
    /// 不能边等边蹭近,否则触发距离不再对应 grab_area。
    #[test]
    fn engaged_straight_holds_forward() {
        // 正常追球:直线段按面积分档前进。
        assert_eq!(straight_forward(0.10, false), approach_speed(0.10));
        assert_eq!(straight_forward(0.30, false), approach_speed(0.30));
        // engage 后,不管面积多大,直线段停住。
        assert_eq!(straight_forward(0.30, true), 0);
        assert_eq!(straight_forward(0.10, true), 0);
    }

    /// Backoff 到期的复判决策表:仍太近(面积达上限或球底出镜头)→再退
    /// (有重试上限),退过头/封顶仍贴脸→取消,落在带内→盲转。
    #[test]
    fn backoff_next_decision_table() {
        let cfg = gate_cfg(); // area=0.30, max=0.35
        assert_eq!(backoff_next(0.42, false, &cfg, 0), BackoffNext::ReBackoff);
        assert_eq!(
            backoff_next(0.42, false, &cfg, GRAB_BACKOFF_RETRY_MAX),
            BackoffNext::Abort,
            "重试封顶仍太近:回追球重新逼近,不盲抓"
        );
        assert_eq!(
            backoff_next(0.10, true, &cfg, 0),
            BackoffNext::ReBackoff,
            "裁切区面积读数失真(ema 被钉低),球底出镜头单独就构成继续后退"
        );
        assert_eq!(
            backoff_next(0.10, true, &cfg, GRAB_BACKOFF_RETRY_MAX),
            BackoffNext::Abort,
            "封顶后仍贴脸也不得硬抓"
        );
        assert_eq!(backoff_next(0.32, false, &cfg, 0), BackoffNext::Turn);
        assert_eq!(
            backoff_next(0.25, false, &cfg, 0),
            BackoffNext::Abort,
            "退过头应回追球重新逼近"
        );
        assert_eq!(
            backoff_next(0.0, false, &cfg, 0),
            BackoffNext::Abort,
            "没看到球(未观测)不得硬抓"
        );
        // 贴边但面积在可抓带内（grab_area .. 0.90*grab_area_max）→ 正常进 Turn，不误 Abort；
        // 贴边且面积逼近上限（≥ 0.90*grab_area_max，如削矮畸变）→ 仍判过近 ReBackoff。
        assert_eq!(
            backoff_next(0.31, true, &cfg, 0),
            BackoffNext::Turn,
            "带内仅触及底边余量不应误判过近或 Abort"
        );
        assert_eq!(
            backoff_next(0.28, true, &cfg, 0),
            BackoffNext::Abort,
            "退到了带外偏远处不硬抓(12-19 下午 0.375/0.407 两次直接抓全部空抓)"
        );
        assert_eq!(
            backoff_next(0.33, true, &cfg, 0),
            BackoffNext::ReBackoff,
            "逼近面积上限且贴边仍应继续后退"
        );
        // 实车窗口（grab_area=0.42, grab_area_max=0.58）：实测 3/3 稳抓甜点 ema=0.48 即使贴边也应直接 Turn。
        let mut board = config::Config::default();
        board.grab.grab_area = 0.42;
        board.grab.grab_area_max = 0.58;
        assert_eq!(backoff_next(0.48, true, &board, 0), BackoffNext::Turn);
        assert_eq!(backoff_next(0.54, true, &board, 0), BackoffNext::ReBackoff);
        assert_eq!(backoff_next(0.59, false, &board, 0), BackoffNext::ReBackoff);
    }

    /// 球底贴出画面底边即判裁切;余量 BOTTOM_CLIP_PX 内算贴边。
    #[test]
    fn ball_bottom_clipped_boundary() {
        let mut d = Detection {
            bbox: Box2d {
                x: 320.0,
                y: 150.0,
                w: 300.0,
                h: 300.0,
            },
            ..Detection::default()
        }; // y2 = 300
        assert!(
            !ball_bottom_clipped(&d, 360),
            "框底远离底边、长宽等形不算裁切"
        );
        d.bbox.y = 208.0; // y2 = 358 = 360 - BOTTOM_CLIP_PX
        assert!(ball_bottom_clipped(&d, 360), "贴到余量线即算裁切");
        d.bbox.y = 207.0; // y2 = 357 < 358
        assert!(ball_bottom_clipped(&d, 360), "探进余量线以内同样算裁切");
        d.bbox.y = 205.0; // y2 = 355,距底边 5px > 4px 余量
        assert!(
            !ball_bottom_clipped(&d, 360),
            "余量外不判裁切,避免边缘抖动误触发"
        );
    }

    /// 长宽差信号:框被削矮(w−h 超 20px)时即使没贴到画面底边也算出镜头;
    /// 实测锚点:全框 303×295(差 8)不触发,裁切帧 395×339(差 56)触发。
    #[test]
    fn ball_clipped_by_aspect_distortion() {
        let mut d = Detection {
            bbox: Box2d {
                x: 320.0,
                y: 132.5,
                w: 303.0,
                h: 295.0,
            },
            ..Detection::default()
        }; // y2 = 280,armtest 最佳爪位,完整在框内
        assert!(
            !ball_bottom_clipped(&d, 360),
            "全框贴脸(差 8px)不该误触裁切判定"
        );
        d.bbox = Box2d {
            x: 320.0,
            y: 150.0,
            w: 395.0,
            h: 339.0,
        }; // y2 = 319,未贴底边,但 w−h = 56 > 20
        assert!(ball_bottom_clipped(&d, 360), "削矮畸变单独构成出镜头判定");
        d.bbox = Box2d {
            x: 320.0,
            y: 150.0,
            w: 300.0,
            h: 279.0,
        }; // w−h = 21,刚过阈值
        assert!(ball_bottom_clipped(&d, 360));
        d.bbox = Box2d {
            x: 320.0,
            y: 150.0,
            w: 300.0,
            h: 281.0,
        }; // w−h = 19,阈值内不触发
        assert!(!ball_bottom_clipped(&d, 360));
    }

    /// 平滑比例转向幅值：小偏置柔和起步（不猛抽），大偏置平滑增至配置上限，
    /// 近距原地转下限保持在静摩擦安全线以上（≥20）。
    #[test]
    fn smooth_turn_amplitude_scales_monotonically_with_offset() {
        let cfg: config::Config =
            toml::from_str(include_str!("../akars.toml")).expect("akars.toml 应能解析");
        let ch = cfg.chassis;
        // 远距差速段：小偏置 < 大偏置 <= turn_pulse_speed_diff
        let far_small = smooth_turn_amplitude(40, 640, 0.05, &ch);
        let far_big = smooth_turn_amplitude(260, 640, 0.05, &ch);
        assert!(far_small >= 5 && far_small < far_big && far_big <= ch.turn_pulse_speed_diff);
        // 近距原地转段：小偏置（20..60px）明显小于满幅，且 ≥18 保证柔和破除旋转静摩擦
        let near_small = smooth_turn_amplitude(35, 640, 0.25, &ch);
        let near_big = smooth_turn_amplitude(320, 640, 0.25, &ch);
        assert!(
            near_small >= 18 && near_small < near_big && near_big == ch.turn_pulse_speed,
            "near_small={near_small}, near_big={near_big}, cap={}",
            ch.turn_pulse_speed
        );
    }

    // ── 第13次修改:停得准 + 找得到 ─────────────────────────────────────────

    fn board_cfg() -> config::Config {
        // 实车窗口:0.42~0.52,停车线 0.44(窗口中段偏近一侧,0.41 以远实测空抓)。
        let mut cfg = config::Config::default();
        cfg.grab.grab_area = 0.42;
        cfg.grab.grab_area_max = 0.52;
        cfg.grab.grab_stop_area = GRAB_STOP_AREA;
        cfg.grab.grab_confirm_ms = 50;
        cfg
    }

    fn obs_at(z: f32, v: f32) -> crate::chase::ChaseObservation {
        let c = crate::chase::DEFAULT_DIST_SCALE_M;
        crate::chase::ChaseObservation {
            z_hat: z,
            closing_speed: v,
            area_ema: ((c / z).powi(2)).clamp(0.0, 1.0),
            ..crate::chase::ChaseObservation::default()
        }
    }

    /// 停车线夹在可抓带内:窗口仍由 grab_area / grab_area_max 定义。
    #[test]
    fn stop_line_is_clamped_inside_grab_band() {
        let mut cfg = board_cfg();
        assert_eq!(GrabGate::stop_line(&cfg), 0.44);
        cfg.grab.grab_stop_area = 0.90;
        assert_eq!(GrabGate::stop_line(&cfg), 0.51, "越过太近线:压到带内上沿之下");
        cfg.grab.grab_stop_area = 0.0;
        assert_eq!(GrabGate::stop_line(&cfg), 0.42, "低于带下沿:抬到 grab_area");
        cfg.grab.grab_area_max = 0.40;
        assert_eq!(GrabGate::stop_line(&cfg), 0.42, "带配反了:退回 grab_area");
    }

    /// 门控按"预测滑停点"判够近:面积还只有 0.33、但车速 0.08m/s 滑停后会到 0.51 → 立刻进线
    /// 刹车;同样的面积、车没动 → 不进线。
    #[test]
    fn gate_engages_on_predicted_stop_point() {
        let cfg = board_cfg();
        let mut robot = RobotState::default();
        let t0 = Instant::now();
        let still = grab_hold(&mut robot, &obs_at(0.125, 0.0), 320, W, t0, &cfg);
        assert!(!robot.gate.engaged, "面积 0.33 且车没动:还不够近");
        let _ = still;
        let mut robot = RobotState::default();
        let _ = grab_hold(&mut robot, &obs_at(0.125, 0.08), 320, W, t0, &cfg);
        assert!(
            robot.gate.engaged,
            "按 0.08m/s 滑停会到 {:.3}:现在就该刹",
            0.125 - (0.08 * cfg.chassis.chase_brake_lag_s + 0.08 * 0.08 / 0.76)
        );
    }

    /// 进线后要等车真正停住(300ms)才下爪;停在了带外偏远处不抓、放开门控再爬,并把预测
    /// 滑行减半(下一次不会又停短)。
    #[test]
    fn grab_hold_settles_before_firing_and_rejects_short_stop() {
        let cfg = board_cfg();
        let mut robot = RobotState::default();
        let t0 = Instant::now();
        let obs = obs_at(0.106, 0.0); // 面积 0.46,带内
        let h0 = grab_hold(&mut robot, &obs, 320, W, t0, &cfg);
        assert!(robot.gate.engaged && !h0.fired, "刚进线:先不下爪");
        let h1 = grab_hold(
            &mut robot,
            &obs,
            320,
            W,
            t0 + Duration::from_millis(cfg.grab.grab_settle_ms - 50),
            &cfg,
        );
        assert!(!h1.fired, "车还没停稳");
        let h2 = grab_hold(
            &mut robot,
            &obs,
            320,
            W,
            t0 + Duration::from_millis(cfg.grab.grab_settle_ms + 20),
            &cfg,
        );
        assert!(h2.fired && !h2.short, "停稳后带内下爪");

        // 进线时还带着速度(预测滑停面积 ≥ 0.44 才进线),停住后面积落在 0.405(带下沿之外):
        // 不抓,门控放开,滑行预测减半。
        let mut robot = RobotState::default();
        let moving = obs_at(0.125, 0.08);
        let t1 = Instant::now();
        let _ = grab_hold(&mut robot, &moving, 320, W, t1, &cfg);
        assert!(robot.gate.engaged, "带着速度进线");
        let far = obs_at(0.113, 0.0);
        let _ = grab_hold(&mut robot, &far, 320, W, t1 + Duration::from_millis(400), &cfg);
        let h = grab_hold(&mut robot, &far, 320, W, t1 + Duration::from_millis(460), &cfg);
        assert!(!h.fired && h.short, "偏远处不下爪");
        assert!(!robot.gate.engaged, "门控放开,纵向闭环接着爬");
        assert_eq!(robot.lead_scale, 0.5);
    }

    /// 近距目标连续性:近球面积一帧骤降 → 判为切到了远处小球;远处/小幅下降不算。
    #[test]
    fn target_switch_is_a_sudden_collapse_of_a_near_ball() {
        assert!(is_target_switch(0.40, 0.033), "12-19 上午逐帧日志原值");
        assert!(is_target_switch(0.52, 0.12));
        assert!(!is_target_switch(0.10, 0.02), "上一帧本来就不近");
        assert!(!is_target_switch(0.30, 0.10), "后退一帧的距离变化不到 4 倍");
        assert!(!is_target_switch(0.30, 0.30));
    }

    /// "回到来时的桶":投完桶倒退停住,桶在车尾正后方 0.4m。出发后净左转了(找球扫了 3 拍,球在
    /// 画面右侧 27°),直线开过去抓到 —— 桶在车后偏左约 155°:接着往左转,预计 6 拍,先连续转
    /// (155° − 40°) / 120°/s ≈ 0.96s,剩下约一拍半交给逐拍扫。
    #[test]
    fn return_memory_points_back_at_the_bucket_after_a_trip() {
        let step = 360.0 / 13.0;
        let mut ret = ReturnMemory::default();
        assert!(ret.awaiting_ball(), "开机后就等着记第一颗球");
        ret.at_bucket(0.4);
        for _ in 0..3 {
            ret.turned(1, step);
        }
        assert!(ret.awaiting_ball(), "扫过之后看到球要记一笔");
        let (beta, range) = ball_sighting(320 + 275, 640, 0.6);
        assert!((-27.1..-26.9).contains(&beta), "球心偏右 275px ≈ 偏右 27°,实际 {beta}");
        ret.sees_ball(beta, range);
        assert!(!ret.awaiting_ball(), "追同一颗球的过程中不重复记");
        let plan = ret.plan(step, RETURN_JUMP_LEAD_DEG).unwrap();
        assert_eq!(plan.dir, 1, "出发以来净左转:桶在左后方,接着往左转");
        assert!(
            (152..=158).contains(&plan.bearing_deg),
            "桶在身后约 155°,实际 {}",
            plan.bearing_deg
        );
        assert_eq!(plan.expect_steps, 6, "155° / 27.7° ≈ 5.6 拍");
        assert!(
            (940..=975).contains(&plan.jump_ms),
            "(155° − 40°) / 120°/s ≈ 0.96s,实际 {}ms",
            plan.jump_ms
        );
        assert_eq!(
            ret.plan(step, RETURN_JUMP_LEAD_DEG),
            Some(plan),
            "重复问(球已结算)结果不变"
        );
    }

    /// 出发后净右转:桶在右后方,接着往右转。桶离车头不到留的角度就不预转。
    #[test]
    fn return_memory_follows_the_net_turn_and_skips_tiny_jumps() {
        let step = 360.0 / 13.0;
        let mut ret = ReturnMemory::default();
        ret.at_bucket(0.4);
        for _ in 0..4 {
            ret.turned(-1, step);
        }
        let (beta, _) = ball_sighting(320 - 197, 640, 0.3);
        assert!((19.9..20.1).contains(&beta), "球心偏左 197px ≈ 偏左 20°,实际 {beta}");
        ret.sees_ball(beta, 0.3);
        let plan = ret.plan(step, RETURN_JUMP_LEAD_DEG).unwrap();
        assert_eq!(plan.dir, -1, "出发以来净右转:接着往右转");
        assert!(
            (-117..=-112).contains(&plan.bearing_deg),
            "桶在右后方约 115°,实际 {}",
            plan.bearing_deg
        );
        assert_eq!(plan.expect_steps, 4);
        assert!(
            (615..=632).contains(&plan.jump_ms),
            "(115° − 40°) / 120°/s ≈ 0.62s,实际 {}ms",
            plan.jump_ms
        );

        // 掉头方向选错了、桶在转回来的路上:扫了 6 拍之后桶离车头只有 15°,不用预转,直接停着看。
        let mut ret = ReturnMemory::default();
        ret.at_bucket(0.4);
        for _ in 0..6 {
            ret.turned(1, step);
        }
        ret.sees_ball(0.0, 0.15);
        let plan = ret.plan(step, RETURN_JUMP_LEAD_DEG).unwrap();
        assert_eq!(plan.jump_ms, 0, "桶偏左 15°,不到留的 40°:不预转");
        assert_eq!(plan.dir, 1);
        assert_eq!(plan.expect_steps, 1);
    }

    /// 找球时挪过车,或扫了 5 拍以上:里程和每拍转角都只有粗估 —— 连续转多留 30°、封顶 0.8s。
    /// 挪不到 2cm 不算挪。
    #[test]
    fn return_memory_caps_the_jump_when_uncertain() {
        let step = 360.0 / 13.0;
        let mut ret = ReturnMemory::default();
        ret.at_bucket(0.4);
        ret.travelled(0.01);
        assert!(!ret.was_moved());
        ret.travelled(-0.125);
        assert!(ret.was_moved());
        let (x, y, _) = ret.pose();
        assert!((x + 0.125).abs() < 1e-4 && y.abs() < 1e-4, "倒车:沿车头反方向走");
        ret.turned(1, step);
        ret.sees_ball(0.0, 0.8);
        let plan = ret.plan(step, RETURN_JUMP_LEAD_DEG).unwrap();
        assert!(plan.expect_steps >= 5, "桶还在身后,实际 {} 拍", plan.expect_steps);
        assert_eq!(plan.jump_ms, 800, "挪过车:连续转封顶 0.8s");

        // 没挪车,但找球扫了 4 拍:还按正常幅度预转(发车点在正后方 180°)。
        let mut ret = ReturnMemory::default();
        for _ in 0..4 {
            ret.turned(1, step);
        }
        ret.sees_ball(0.0, 0.3);
        let plan = ret.plan(step, RETURN_JUMP_LEAD_DEG).unwrap();
        assert!((1160..=1170).contains(&plan.jump_ms), "(180° − 40°) / 120°/s ≈ 1.17s,实际 {}", plan.jump_ms);
        // 扫了 5 拍:每拍转角误差累计起来了,收着点。
        ret.turned(1, step);
        ret.sees_ball(0.0, 0.3);
        let plan = ret.plan(step, RETURN_JUMP_LEAD_DEG).unwrap();
        assert_eq!(plan.jump_ms, 800, "扫了 5 拍:连续转封顶 0.8s");
    }

    /// 开机第一次:目标是发车点(两个桶分别在发车线两侧)。球在正前方偏右 10°、0.8m,直线开过去
    /// 抓到 —— 发车点正好在正后方(180°):预计 6~7 拍,连续转 (180° − 40°) / 120°/s ≈ 1.17s。
    #[test]
    fn return_memory_from_the_start_point_aims_back_at_it() {
        let step = 360.0 / 13.0;
        let mut ret = ReturnMemory::default();
        let (beta, _) = ball_sighting(320, 640, 0.8);
        assert_eq!(beta, 0.0, "球在画面正中");
        ret.sees_ball(-10.0, 0.8);
        let plan = ret.plan(step, RETURN_JUMP_LEAD_DEG).unwrap();
        assert_eq!(plan.bearing_deg, 180, "发车点在正后方");
        assert_eq!(plan.dir, 1);
        assert!((6..=7).contains(&plan.expect_steps), "180° = 6.5 拍,实际 {}", plan.expect_steps);
        assert!(
            (1160..=1170).contains(&plan.jump_ms),
            "(180° − 40°) / 120°/s ≈ 1.17s,实际 {}ms",
            plan.jump_ms
        );
        let (x, y, psi) = ret.pose();
        assert!((x - (0.8 - RETURN_BALL_STOP_M) * 10.0_f32.to_radians().cos()).abs() < 1e-4);
        assert!((y + (0.8 - RETURN_BALL_STOP_M) * 10.0_f32.to_radians().sin()).abs() < 1e-4);
        assert!((psi + 10.0).abs() < 1e-3, "开到球旁时车头朝着球");
    }

    /// 一颗球没抓到丢了、找球又看到一颗:认为车已经开到了上一颗旁边,新的一颗从现在的车位姿记起。
    #[test]
    fn return_memory_commits_the_previous_ball_on_a_new_sighting() {
        let mut ret = ReturnMemory::default();
        ret.sees_ball(0.0, 0.5);
        ret.turned(1, 90.0);
        ret.sees_ball(0.0, 0.5);
        let (x, y, psi) = ret.pose();
        let d = 0.5 - RETURN_BALL_STOP_M;
        assert!((x - d).abs() < 1e-4 && y.abs() < 1e-4, "上一颗球旁:{d}m,实际 ({x},{y})");
        assert!((psi - 90.0).abs() < 1e-3, "看到它之后转的 90° 照算");
        ret.plan(32.7, RETURN_JUMP_LEAD_DEG).unwrap();
        let (x, y, psi) = ret.pose();
        assert!(
            (x - d).abs() < 1e-4 && (y - d).abs() < 1e-4 && (psi - 90.0).abs() < 1e-3,
            "抓到第二颗:从上一颗旁沿 90° 方向再走 {d}m,实际 ({x},{y},{psi})"
        );
    }

    /// 方位角换算:画面中线为 0,右负左正;640 宽下偏 320px(画面边)≈ 30.6°。
    #[test]
    fn ball_sighting_signs_and_wrap() {
        assert!((ball_sighting(320, 640, 1.0).0).abs() < 1e-4);
        let (right, range) = ball_sighting(0, 640, 1.0);
        assert!((right - 30.6).abs() < 0.1, "画面左边缘:偏左 30.6°,实际 {right}");
        assert_eq!(range, 1.0);
        assert!((ball_sighting(640, 640, 1.0).0 + 30.6).abs() < 0.1, "画面右边缘:偏右 30.6°");
        assert_eq!(wrap_deg(190.0), -170.0);
        assert_eq!(wrap_deg(-190.0), 170.0);
        assert_eq!(wrap_deg(180.0), 180.0);
        assert_eq!(wrap_deg(-180.0), 180.0);
        assert_eq!(wrap_deg(540.0), 180.0);
    }

    /// 定点扫描的节拍:起转一拍 → 至少两帧且满 dwell 时长的停稳 → 计一拍;每满 `move_every`
    /// 拍挪一次车;看到目标 `stop` 之后清本轮计数。转拍一发出就计入 `spins`(方向记忆在球被
    /// 看到那一刻就要用,不能等停稳)。
    #[test]
    fn scan_search_alternates_spin_and_dwell_and_counts_steps() {
        let mut cfg = config::Config::default();
        cfg.chassis.scan_spin_ms = 0;
        cfg.chassis.scan_dwell_ms = 0;
        let mut scan = ScanSearch::default();
        scan.dir = 1;
        let mut motor = Motor::mock();
        let mut moves = Vec::new();
        // 停稳时长按墙钟计(下限 1ms):每次调用之间真过 2ms。
        let step = |scan: &mut ScanSearch, motor: &mut Motor, moves: &mut Vec<u8>| {
            std::thread::sleep(Duration::from_millis(2));
            scan.step(motor, Instant::now(), &cfg, (-32, 32), 3, |_, n| moves.push(n));
        };
        step(&mut scan, &mut motor, &mut moves); // 起转
        assert!(scan.is_in_dwell(), "转完立刻进入停稳");
        assert_eq!(scan.spins(), 1, "转拍一发出就计,不等停稳");
        step(&mut scan, &mut motor, &mut moves); // 停稳第 1 帧
        assert_eq!(scan.turn_steps(), 0, "停稳不满两帧不计拍");
        step(&mut scan, &mut motor, &mut moves); // 计第 1 拍并起转
        assert_eq!((scan.spins(), scan.turn_steps()), (2, 1));
        assert!(moves.is_empty(), "第 1 拍:还没到挪车的时候");
        for _ in 0..4 {
            step(&mut scan, &mut motor, &mut moves);
        }
        assert_eq!((scan.spins(), scan.turn_steps()), (3, 3), "每两帧一拍");
        assert_eq!(moves, vec![1], "满 3 拍挪一次车");
        for _ in 0..6 {
            step(&mut scan, &mut motor, &mut moves);
        }
        assert_eq!((scan.spins(), scan.turn_steps()), (5, 6), "挪车那一拍不另发转拍");
        assert_eq!(moves, vec![1, 2], "再满 3 拍再挪一次");
        scan.stop();
        assert_eq!(
            (scan.spins(), scan.turn_steps()),
            (0, 0),
            "看到目标:本轮清零"
        );
        assert!(!scan.is_in_dwell());
        // 找桶起手连续转掉的拍数计入本轮:满一圈才挪车。
        scan.skip_turns(3);
        assert_eq!(scan.turn_steps(), 3);
        scan.skip_turns(2);
        assert_eq!(scan.turn_steps(), 5);
        scan.stop();
        assert_eq!(scan.turn_steps(), 0);
    }

    /// 右转扫描:两轮指令取左转的相反数;转拍照计,方向留给方向记忆。
    #[test]
    fn scan_search_mirrors_wheels_for_right_turns() {
        assert_eq!(scan_wheels((-32, 32), 1), (-32, 32));
        assert_eq!(scan_wheels((-32, 32), -1), (32, -32));
        let mut cfg = config::Config::default();
        cfg.chassis.scan_spin_ms = 0;
        cfg.chassis.scan_dwell_ms = 0;
        let mut scan = ScanSearch::default();
        scan.dir = -1;
        let mut motor = Motor::mock();
        for _ in 0..3 {
            std::thread::sleep(Duration::from_millis(2));
            scan.step(&mut motor, Instant::now(), &cfg, (-32, 32), 0, |_, _| {});
        }
        assert_eq!((scan.turn_steps(), scan.dir), (1, -1), "右转一拍:计 1 拍,方向为右");
    }

    /// 调试模式退出前把逐帧日志拷到 SD:整份拷过去并覆盖旧文件;源不存在时返回错误而不 panic。
    #[test]
    fn frame_log_is_copied_and_synced_at_exit() {
        let base = std::env::temp_dir().join(format!("akars_logtest_{}", std::process::id()));
        let src_dir = base.join("run");
        let dst_dir = base.join("root");
        std::fs::create_dir_all(&src_dir).unwrap();
        std::fs::create_dir_all(&dst_dir).unwrap();
        let body = b"[detect] area=0.42\n";
        let src = src_dir.join("akars.log");
        std::fs::write(&src, body).unwrap();
        std::fs::write(dst_dir.join("akars.log"), b"old").unwrap();
        let n = copy_file_synced(src.to_str().unwrap(), dst_dir.to_str().unwrap()).unwrap();
        assert_eq!(n as usize, body.len());
        assert_eq!(std::fs::read(dst_dir.join("akars.log")).unwrap(), body);
        assert!(
            copy_file_synced(
                src_dir.join("missing").to_str().unwrap(),
                dst_dir.to_str().unwrap()
            )
            .is_err()
        );
        let _ = std::fs::remove_dir_all(&base);
    }
}
