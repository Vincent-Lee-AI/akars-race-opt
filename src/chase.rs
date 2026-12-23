//! 追球纵向闭环控制模块（选项 B）：α-β 纵向状态观测器 + 恒减速度平方根制动 PD + 抗静摩擦缓爬。
//!
//! 架构分工：
//! - **纵向（本模块）**：在物理等效距离空间 `z = C / sqrt(area)` 做 α-β 滤波（稳态卡尔曼滤波），
//!   输出平滑距离 `z_hat` 与接近速度 `closing_speed`；采用平方根制动曲线 `v_ref(dz)` + 速度 PD 闭环
//!   + 预测滑停点提前硬停 + `dz > 6mm` 抗静摩擦缓爬，实现“1m 外全速冲、近处稳停不顶球、不卡静摩擦”；
//! - **横向（`src/robot.rs` 原厂三态直道锁定 `Straight / Correcting / Settling`）**：保持直道严格
//!   `L = R` 零差速，远处用 `turn_pulse_speed_diff` 轻柔微修，近处原地转并带静摩擦卡死自救。
//! - **短漏检保持与自适应野值门限**：1~3 帧短漏检用观测器外推，不清空 `GrabGate`；野值门限随距离
//!   按相对比例 `max(0.18m, 0.35 * z)` 放宽，避免 1m 远处 YOLO 框 ±2px 抖动误杀真实帧。

use crate::config::Config;

/// 相机距离换算常数：`z = C / sqrt(area)`（单位：米）。
///
/// 标定自本车实测：`grab_area = 0.39` 对应理想抓球点约 `0.115m`，
/// `C = 0.115 * sqrt(0.39) ≈ 0.072m`。
pub const DEFAULT_DIST_SCALE_M: f32 = 0.072;

/// 纵向距离野值门限下限（米）；实际门限随距离按 `max(MIN, 0.35 * z)` 自适应放宽。
const DIST_OUTLIER_GATE_MIN_M: f32 = 0.18;
/// 连续多少帧偏离预测后强制接受新位置（防止目标真实跃变后锁死在旧位置）。
const OUTLIER_RECOVER_STREAK: u8 = 2;

/// 短漏检允许预测保持的最大帧数（超过此值视为真丢球，复位观测器并进入原地等待/搜索）。
pub const SHORT_MISS_HOLD_FRAMES: i32 = 3;

/// 一维恒速 α-β 状态观测器（稳态卡尔曼滤波的解析形式）。
#[derive(Clone, Copy, Debug, Default)]
pub struct AlphaBeta1D {
    pub pos: f32,
    pub vel: f32,
    pub initialized: bool,
    outlier_streak: u8,
}

impl AlphaBeta1D {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// 输入一帧新量测，返回 `(滤波后位置, 滤波后速度, 本帧是否触发野值抑制)`。
    ///
    /// `relative_gate_frac > 0` 时，门限额外考虑 `relative_gate_frac * |pos_pred|`，
    /// 避免远处小目标框 ±2px 量化噪声被误判成野值。
    pub fn update(
        &mut self,
        meas: f32,
        dt: f32,
        alpha: f32,
        beta: f32,
        gate_min: f32,
        relative_gate_frac: f32,
        vel_limit: f32,
    ) -> (f32, f32, bool) {
        let dt = dt.clamp(0.02, 0.25);
        if !self.initialized {
            self.pos = meas;
            self.vel = 0.0;
            self.initialized = true;
            self.outlier_streak = 0;
            return (self.pos, self.vel, false);
        }

        let pos_pred = self.pos + self.vel * dt;
        let residual = meas - pos_pred;
        let scale_term = (relative_gate_frac * pos_pred.abs()).max(0.35 * self.vel.abs() * dt);
        let gate = gate_min.max(scale_term);

        if residual.abs() > gate && self.outlier_streak < OUTLIER_RECOVER_STREAK {
            // 单帧野值直接保持预测位置、不向野值拉偏，也不污染速度估计。
            self.outlier_streak += 1;
            self.pos = pos_pred;
            self.vel = (self.vel * 0.9).clamp(-vel_limit, vel_limit);
            return (self.pos, self.vel, true);
        }

        let recovering = self.outlier_streak >= OUTLIER_RECOVER_STREAK;
        self.outlier_streak = 0;
        let alpha = alpha.clamp(0.05, 1.0);
        let beta = beta.clamp(0.0, 0.5);
        if recovering {
            let pos_new = pos_pred + 0.85 * residual;
            let vel_new = (residual / dt * 0.5).clamp(-vel_limit, vel_limit);
            self.pos = pos_new;
            self.vel = vel_new;
            return (self.pos, self.vel, false);
        }
        let pos_new = pos_pred + alpha * residual;
        let vel_new = (self.vel + (beta / dt) * residual).clamp(-vel_limit, vel_limit);
        self.pos = pos_new;
        self.vel = vel_new;
        (self.pos, self.vel, false)
    }

    /// 短漏检预测：按当前速度外推并指数衰减速度，避免状态发散或突变复位。
    pub fn predict_miss(
        &mut self,
        dt: f32,
        vel_decay: f32,
        min_pos: Option<f32>,
    ) -> Option<(f32, f32)> {
        if !self.initialized {
            return None;
        }
        let dt = dt.clamp(0.02, 0.20);
        let mut next_pos = self.pos + self.vel * dt;
        if let Some(floor) = min_pos {
            next_pos = next_pos.max(floor);
        }
        let next_vel = self.vel * vel_decay.clamp(0.0, 0.95);
        self.pos = next_pos;
        self.vel = next_vel;
        Some((self.pos, self.vel))
    }
}

/// 单帧纵向观测器输出（物理单位，直接供控制器与黑匣子日志使用）。
#[derive(Clone, Copy, Debug, Default)]
pub struct ChaseObservation {
    /// 滤波后的等效物理距离（米）。
    pub z_hat: f32,
    /// 径向接近速度（米/秒，正值 = 正在靠近球）。
    pub closing_speed: f32,
    /// 由 `z_hat` 反算的滤波面积比（与 `GrabGate` 统一口径）。
    pub area_ema: f32,
    /// 本帧量测是否被野值门限抑制。
    pub outlier_suppressed: bool,
    /// 是否来自短漏检预测（本帧未检出球）。
    pub predicted: bool,
}

/// 纵向闭环输出的前进速度与停车指令（横向转向由 `servo_step` 三态直道锁定叠加）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LongitudinalCmd {
    /// 期望前进速度指令（`0..=100`，喂给 `servo_step` 的直道前进 / 差速偏置）。
    pub forward_cmd: i32,
    /// 纵向已到位或预测即将滑停到位，无转向时必须硬刹停（`motor.hard_stop()`）。
    pub hard_stop: bool,
    /// 抗静摩擦缓爬前馈当前值（用于黑匣子诊断）。
    pub stiction_boost: i32,
}

/// 追球纵向闭环控制器状态（保持 `Copy` 以嵌入 `RobotState`）。
#[derive(Clone, Copy, Debug, Default)]
pub struct ChaseController {
    dist_obs: AlphaBeta1D,
    /// 纵向抗静摩擦破冰前馈（cmd 单位，0..=24）。
    stiction_ff: f32,
    /// 近距停滞确认帧数,用于区分“真卡静摩擦”与正常减速过渡。
    stall_frames: u8,
    /// 近距破冰脉冲后的观测冷却帧数（跨过 2 帧视觉延迟再决定是否继续加力，防止冲过头顶球）。
    creep_cooldown: u8,
    /// 最近 3 个观测帧的等效距离:速度估计不可信时(见 `vel_stale`),改用"位置没变"判卡死。
    z_hist: [f32; 3],
    /// 速度估计不可信的剩余帧数:观测器刚(重)初始化、或刚经历过漏检预测之后的几帧里,
    /// 速度读数≈0 并不代表车没动。
    vel_stale: u8,
    /// 经斜率限制的参考速度(米/秒),见 `NEAR_ZONE_M` / `REF_SLEW_STEP_MPS`。
    v_ref_slew: f32,
    /// 近距爬行指令(cmd,绝对值;0 = 还没学过):刚能让车从静止爬起来的那一档,见 `CREEP_ZONE_M`。
    /// 是底盘/地面/电池的属性,`reset()` 不清,跨抓取保留。
    creep_cmd: f32,
    /// 当前爬行指令已连续加到轮上的帧数(≥ 2 才能把观测到的车速归因于它)。
    creep_frames: u8,
}

/// 判"位置没变"的窗口(米):最近几个观测帧的等效距离与当前值相差都小于它才算车没动。
const STALL_Z_WINDOW_M: f32 = 0.004;
/// 速度估计不可信的帧数(≥ 2 帧视觉延迟 + 1 帧更新)。
const VELOCITY_STALE_FRAMES: u8 = 3;
/// 近距区(距抓球线小于此值,米):区内参考速度按斜率爬升,重新起步不顶头。
const NEAR_ZONE_M: f32 = 0.12;
/// 近距区参考速度每帧最多上升这么多(米/秒;按 55ms 帧约合 0.4 m/s²)。
const REF_SLEW_STEP_MPS: f32 = 0.022;
/// 爬行区(距抓球线小于此值,米):区内记住并持续给"刚能让车爬起来"的指令,见 `step_longitudinal`。
/// 取 6cm:制动包络在这里已把速度伺服的输出压到 12~24 cmd(19~28% PWM),正跨在静摩擦门限上,
/// 车会以 0.013 m/s 的速度"蜗行"(标定仿真 5cm 走了 1.5s)。
const CREEP_ZONE_M: f32 = 0.06;
/// 距抓球线小于此值(米)时爬行指令不受速度参考约束:一直爬进抓球区再硬停。更远处只在车速低于
/// 参考速度(伺服本来就想加速)时才托底,制动包络照常起作用。
const CREEP_FORCE_ZONE_M: f32 = 0.03;
/// 爬行指令起步值 / 下限 / 上限(cmd)。起步 12 ≈ 20.6% PWM,贴近 12-19 实测直行静摩擦门限
/// (20.5~22.4%):门限再低 3~4 个百分点(电池更满)时它也只让车爬 0.02~0.05 m/s,不会冲。
/// 下限 8 ≈ 18.1% PWM(再低就被速度伺服自身的输出盖过,没有意义);
/// 上限 20 ≈ 25.6% PWM,实测约 0.03~0.07 m/s。
const CREEP_CMD_START: f32 = 12.0;
const CREEP_CMD_MIN: f32 = 8.0;
const CREEP_CMD_MAX: f32 = 20.0;
/// 爬行速度目标带(米/秒):观测到车速低于 `CREEP_V_MIN` 就加一档,高于 `CREEP_V_MAX` 就退一档。
/// 0.025~0.04 m/s:视觉延迟 3 帧 + 滑行,停住只多滑 5~7mm,抓球窗口(0.42~0.52,深 11mm)还剩一半余量;
/// 再慢则最后几厘米白白耗时(旧逻辑 0.0035 m/s,一次逼近 8~10 秒)。
const CREEP_V_MIN: f32 = 0.025;
const CREEP_V_MAX: f32 = 0.040;
/// 爬行指令加到轮上之后,至少过这么多帧(视觉延迟 2 帧 + 速度滤波 2 帧)才允许判"太慢/太快"。
const CREEP_LATENCY_FRAMES: u8 = 4;

impl ChaseController {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        self.dist_obs.reset();
        self.stiction_ff = 0.0;
        self.stall_frames = 0;
        self.creep_cooldown = 0;
        self.z_hist = [0.0; 3];
        self.vel_stale = VELOCITY_STALE_FRAMES;
        self.v_ref_slew = 0.0;
        self.creep_frames = 0;
    }

    pub fn is_initialized(&self) -> bool {
        self.dist_obs.initialized
    }

    /// 当前记住的近距爬行指令(cmd,取整;0 = 还没学过),供黑匣子日志诊断。
    pub fn creep_cmd(&self) -> i32 {
        self.creep_cmd.round() as i32
    }

    /// 将原始面积比 `area_ratio` 喂入纵向 α-β 观测器。
    pub fn observe(&mut self, raw_area: f32, dt: f32, cfg: &Config) -> ChaseObservation {
        let c_scale = cfg.chassis.chase_dist_scale.max(0.01);
        let safe_area = raw_area.max(0.0005);
        let z_meas = c_scale / safe_area.sqrt();
        let reinitialized = !self.dist_obs.initialized;

        // 纵向距离：alpha=0.55, beta=0.12（阻尼比 ~0.85），相对野值门限 0.35*z 避免 1m 远处误杀。
        let (z_hat, vz, outlier) = self.dist_obs.update(
            z_meas,
            dt,
            0.55,
            0.12,
            DIST_OUTLIER_GATE_MIN_M,
            0.35,
            1.2,
        );

        let z_pos = z_hat.max(0.03);
        let area_ema = ((c_scale / z_pos).powi(2)).clamp(0.0, 1.0);
        self.z_hist = [self.z_hist[1], self.z_hist[2], z_pos];
        if reinitialized {
            // 首帧速度恒为 0:之后的几帧速度读数不可信。
            self.vel_stale = VELOCITY_STALE_FRAMES;
        } else {
            self.vel_stale = self.vel_stale.saturating_sub(1);
        }

        ChaseObservation {
            z_hat: z_pos,
            closing_speed: -vz,
            area_ema,
            outlier_suppressed: outlier,
            predicted: false,
        }
    }

    /// 短漏检（1~3 帧）预测保持：不重置滤波器，温和衰减速度。
    pub fn predict_miss(&mut self, dt: f32, cfg: &Config) -> Option<ChaseObservation> {
        let c_scale = cfg.chassis.chase_dist_scale.max(0.01);
        let (z_hat, vz) = self.dist_obs.predict_miss(dt, 0.55, Some(0.03))?;
        // 漏检期间速度估计靠衰减外推,恢复观测后头几帧不可信。
        self.vel_stale = VELOCITY_STALE_FRAMES;
        let z_pos = z_hat.max(0.03);
        let area_ema = ((c_scale / z_pos).powi(2)).clamp(0.0, 1.0);

        Some(ChaseObservation {
            z_hat: z_pos,
            closing_speed: -vz,
            area_ema,
            outlier_suppressed: false,
            predicted: true,
        })
    }

    /// 计算纵向闭环前进指令：恒减速度平方根制动曲线 + 速度 PD + 预测滑停点提前硬停 + 抗静摩擦缓爬。
    ///
    /// `allow_stiction_creep` 在横向原地转（`turn != 0` 且 `bias = 0`）期间传 `false`：
    /// 此时纵向静摩擦积分器不累加（防止转完后突然前冲），但也**不清零** —— 前馈是底盘
    /// 起步所需的驱动,清零会让"球一偏离车道"变成永远起步不了(见函数内注释)。
    pub fn step_longitudinal(
        &mut self,
        obs: &ChaseObservation,
        engaged: bool,
        allow_stiction_creep: bool,
        cfg: &Config,
    ) -> LongitudinalCmd {
        let c_scale = cfg.chassis.chase_dist_scale.max(0.01);
        let z_grab = c_scale / cfg.grab.grab_area.max(0.05).sqrt();
        let dz = obs.z_hat - z_grab;
        let v = obs.closing_speed;

        let a_brake = cfg.chassis.chase_brake_decel.max(0.10);
        let tau_lag = cfg.chassis.chase_brake_lag_s.max(0.0);
        let v_max = cfg.chassis.chase_v_max.max(0.15);

        let v_ref_target = if dz > 0.0 {
            let radicand = tau_lag * tau_lag + 2.0 * dz / a_brake;
            (a_brake * (-tau_lag + radicand.sqrt())).clamp(0.0, v_max)
        } else {
            0.0
        };
        // 近距参考速度斜率限制:车从静止重新起步时(硬停之后、漏检之后),速度估计要 2~3 帧才
        // 可信,直接给满参考会让 P 项把车顶过头(12-19 实测 13 次下爪里 2 次"太近"都是这么来的)。
        // 让参考按每帧 0.022 m/s(≈0.4 m/s²)爬升,起步那 0.3s 温和得多;参考要降时立即降。
        if dz >= NEAR_ZONE_M {
            self.v_ref_slew = v_ref_target;
        } else if v_ref_target > self.v_ref_slew {
            self.v_ref_slew = (self.v_ref_slew + REF_SLEW_STEP_MPS).min(v_ref_target);
        } else {
            self.v_ref_slew = v_ref_target;
        }
        let v_ref = self.v_ref_slew;

        // 预测当前动量滑停终点：仅在具有明显滑行速度（v > 0.045 m/s）且动量会滑入抓球点时
        // 才提前收油硬停；既避免 1m 冲刺滑过头顶球，又不因低速微抖在二次重追时反复刹停犹豫。
        let v_pos = v.max(0.0);
        let stop_dist = v_pos * tau_lag + (v_pos * v_pos) / (2.0 * a_brake);
        let z_stop = obs.z_hat - stop_dist;
        let coast_will_land = dz > 0.0 && z_stop <= z_grab + 0.005 && v_pos > 0.045;

        let u_fwd_max = (cfg.chassis.chase_speed_far as f32).max(60.0);
        let u_fwd = if engaged || dz <= 0.0 || coast_will_land {
            self.stiction_ff = 0.0;
            self.stall_frames = 0;
            self.creep_cooldown = 0;
            self.creep_frames = 0;
            self.v_ref_slew = 0.0;
            0.0
        } else {
            // 速度伺服:前馈按参考速度,比例项纠偏。
            let servo = cfg.chassis.chase_kff_v * v_ref + cfg.chassis.chase_kp_v * (v_ref - v);
            // 常态下车没动用速度估计判(v < 0.015);但观测器刚(重)初始化或刚漏检之后的 3 帧,
            // 速度读数≈0 不代表车没动 —— 改看"最近几个观测帧位置都没变"。否则短漏检后会被
            // 误判成卡死而加力,车在球前 8cm 处重新冲过头(仿真实测 z 冲到 0.058m)。
            let stalled = if self.vel_stale > 0 {
                self.z_hist
                    .iter()
                    .all(|z| (z - obs.z_hat).abs() < STALL_Z_WINDOW_M)
            } else {
                v < 0.015
            };
            // 按 motor.speed_scale 反比缩放破冰步长与上限:提速至 76 时保持与 60 相同的物理轮端增量。
            let pwm_scale = (cfg.motor.speed_scale.max(40) as f32 / 60.0).max(1.0);
            // 原地转向纠偏期间(`allow_stiction_creep = false`):不积分、也不清零,原值保持。
            // 破冰前馈是"这辆车从静止起步所需的驱动",是底盘属性而不是转向相位属性 ——
            // 按相位清零时,球只要偏离车道,相位就每 3 帧循环一次,前馈永远停在第一档,
            // 车差 1~2cm 进不了抓球区(实测原地死锁 18~22 秒)。
            if dz < CREEP_ZONE_M {
                // 近距爬行律(距抓球线 6cm 内)。
                //
                // 第一性原理:这辆车"能动"的最小速度由静摩擦决定 —— 12-19 实测 PWM < 20.5% 完全不动,
                // 刚过门限(22~26%)爬 0.03~0.08 m/s,没有比这更慢的匀速可选。所以最后 3cm 不可能
                // "按速度伺服减速停到线上":要么不动,要么以爬行速度进去。旧逻辑在这里每加一档破冰
                // 就封顶 3 帧(u_cap=8),等于 4 帧里只有 1 帧真正给到轮上,且一见车速 > 0.03 就把
                // 前馈清零 —— 车走走停停,标定仿真里 0.35 cm/s,一次逼近 8~10 秒,把无进展看门狗都耗出来。
                //
                // 现在:记住"刚能让车爬起来"的绝对指令 `creep_cmd`(底盘/地面/电池的属性,跨抓取保留),
                // 球在车道内就持续给到这个指令,一直爬进抓球区再硬停(爬行速度 0.025~0.04 m/s,停住只多滑
                // 约 5~7mm,仍在抓球窗口内);车爬得太慢就加一档,偏快就退一档。
                let creep_step = (2.0 / pwm_scale).max(1.25);
                // 爬得太慢的判据:速度滤波可信时看车速(目标见 CREEP_V_MIN),不可信的几帧看位置没变。
                let too_slow = if self.vel_stale > 0 {
                    self.z_hist
                        .iter()
                        .all(|z| (z - obs.z_hat).abs() < STALL_Z_WINDOW_M)
                } else {
                    v < CREEP_V_MIN
                };
                if !allow_stiction_creep {
                    // hold: creep_cmd / stall_frames / creep_cooldown 原值不动。原地转/静置帧里车轮
                    // 没在持续往前爬,"已加到轮上"的帧数重新计 —— 从静止爬起来到速度读数有反应要几帧。
                    self.creep_frames = 0;
                } else if self.creep_cooldown > 0 {
                    // 等视觉延迟(2 帧)把这一档的真实效果送回来再判断;期间指令照常输出,不封顶。
                    self.creep_cooldown -= 1;
                    self.creep_frames = self.creep_frames.saturating_add(1);
                } else if v > CREEP_V_MAX {
                    // 偏快。只有这份爬行指令确实已经在轮上够久(车不是刚滑进来)才归因于它。
                    self.stall_frames = 0;
                    if self.creep_frames >= CREEP_LATENCY_FRAMES && self.creep_cmd > 0.0 {
                        self.creep_cmd = (self.creep_cmd - creep_step).max(CREEP_CMD_MIN);
                        self.creep_cooldown = 2;
                    }
                    self.creep_frames = 0;
                } else if self.creep_cmd > 0.0 && self.creep_frames < CREEP_LATENCY_FRAMES {
                    // 爬行指令(记住的或刚加的)已经在轮上但还没满视觉延迟:先不判太慢。
                    self.creep_frames = self.creep_frames.saturating_add(1);
                } else if too_slow && !obs.predicted {
                    self.stall_frames = self.stall_frames.saturating_add(1);
                    if self.stall_frames >= 2 {
                        self.stall_frames = 0;
                        self.creep_cmd = if self.creep_cmd < CREEP_CMD_START {
                            CREEP_CMD_START
                        } else {
                            (self.creep_cmd + creep_step).min(CREEP_CMD_MAX)
                        };
                        self.creep_cooldown = 2;
                        self.creep_frames = 0;
                    }
                } else {
                    // 爬行速度带内:正是要的状态,保持。
                    self.stall_frames = 0;
                    self.creep_frames = self.creep_frames.saturating_add(1);
                }
                // 爬行指令一旦学到了就持续给(偏快靠退档解决,不靠时断时续);进区时若还带着滑行速度,
                // 上面的 coast_will_land 已先行硬停,轮不到这里给油。
                // 3cm 外只在车速低于参考速度时托底(伺服本来就要加速,只是输出没过静摩擦门限);
                // 3cm 内不等伺服 —— 参考速度在这里趋近于 0,而车要么不动、要么以爬行速度进去。
                let creeping = self.creep_cmd > 0.0 && (dz < CREEP_FORCE_ZONE_M || v <= v_ref);
                self.stiction_ff = if creeping {
                    (self.creep_cmd - servo).max(0.0)
                } else {
                    0.0
                };
                (servo + self.stiction_ff).clamp(0.0, CREEP_CMD_MAX.max(servo.max(0.0)))
            } else {
                // 6cm 外:速度伺服 + 破冰积分(起步/卡住时每帧加一档,动起来后衰减)。
                if !allow_stiction_creep {
                    // hold: stiction_ff / stall_frames 原值不动
                } else if self.creep_cooldown > 0 {
                    self.creep_cooldown -= 1;
                } else if stalled && !obs.predicted {
                    self.stall_frames = 0;
                    self.stiction_ff = (self.stiction_ff + (3.0 / pwm_scale).max(2.0)).min(22.0);
                } else if v > 0.045 {
                    self.stall_frames = 0;
                    self.stiction_ff *= 0.40;
                    if self.stiction_ff < 0.2 {
                        self.stiction_ff = 0.0;
                    }
                }
                let u_cap = if dz < 0.09 {
                    u_fwd_max.min(40.0)
                } else {
                    u_fwd_max
                };
                (servo + self.stiction_ff).clamp(0.0, u_cap)
            }
        };
        let forward_cmd = u_fwd.round() as i32;
        let hard_stop = engaged || dz <= 0.0 || coast_will_land;

        LongitudinalCmd {
            forward_cmd,
            hard_stop,
            stiction_boost: self.stiction_ff.round() as i32,
        }
    }
}

#[cfg(test)]
/// 滑行/硬停时的纵向恒减速度(m/s²),见 `CarSim::step_physics`。
const COAST_DECEL_MPS2: f32 = 0.30;

#[cfg(test)]
mod tests {
    use super::{
        AlphaBeta1D, ChaseController, ChaseObservation, COAST_DECEL_MPS2, Config, LongitudinalCmd,
    };
    use crate::robot::{
        aim_first, grab_hold, steer_decision, stuck_watch_check, track_real_speed, RobotState,
    };
    use std::time::{Duration, Instant};

    /// 离散物理底盘仿真器（按实车 last_run.log 实测地板摩擦标定）：
    /// 1) 直行静摩擦门槛 ~15.5% PWM（实测 L=8/13.8% 不动）
    /// 2) 原地转静摩擦门槛 ~21.5% PWM（实测 L=±21/20.4% 不动）
    /// 3) 约 180~220ms 滑行惯性 + 2 帧 (~110ms) 视觉延迟 + YOLO 噪声
    struct CarSim {
        z: f32,
        y_lat: f32,
        v: f32,
        omega: f32,
        speed_scale: i32,
        min_speed: i32,
        straight_stiction_pwm: f32,
        spin_stiction_pwm: f32,
        /// 轮速 = gain × (|PWM| − knee):门限以上速度从 0 起线性上升的膝点(%PWM)与斜率(m/s 每 %PWM)。
        /// 旧回归用例沿用 (4.5, 0.017);12-19 实测场景用 (21.0, 0.013):当天实测 22~26% PWM 爬行
        /// 0.03~0.08 m/s、63% PWM 约 0.55 m/s,而 (pwm−4.5)×0.017 在 22% 处给 0.30 m/s,偏快约 6 倍。
        wheel_knee_pwm: f32,
        wheel_gain: f32,
    }

    impl CarSim {
        fn new(z: f32, y_lat: f32, straight_stiction_pwm: f32, spin_stiction_pwm: f32) -> Self {
            Self {
                z,
                y_lat,
                v: 0.0,
                omega: 0.0,
                speed_scale: 60,
                min_speed: 18,
                straight_stiction_pwm,
                spin_stiction_pwm,
                wheel_knee_pwm: 4.5,
                wheel_gain: 0.017,
            }
        }

        fn map_pwm(&self, cmd: i32) -> f32 {
            if cmd == 0 {
                return 0.0;
            }
            let sign = cmd.signum() as f32;
            let mag = cmd.abs().min(100) as f32;
            let mapped =
                self.min_speed as f32 + (mag - 1.0) * (100.0 - self.min_speed as f32) / 99.0;
            sign * mapped.min(100.0) * (self.speed_scale as f32) / 100.0
        }

        fn step_physics(&mut self, left_cmd: i32, right_cmd: i32, hard_stop: bool, dt_s: f32) {
            let pwm_l = self.map_pwm(left_cmd);
            let pwm_r = self.map_pwm(right_cmd);
            let is_spin = left_cmd.signum() != right_cmd.signum() && left_cmd != 0 && right_cmd != 0;
            let thresh = if is_spin {
                self.spin_stiction_pwm
            } else {
                self.straight_stiction_pwm
            };

            let wheel_vel = |pwm: f32| -> f32 {
                if pwm.abs() < thresh {
                    0.0
                } else {
                    let eff = (pwm.abs() - self.wheel_knee_pwm).max(0.0);
                    pwm.signum() * (eff * self.wheel_gain)
                }
            };

            let vl = wheel_vel(pwm_l);
            let vr = wheel_vel(pwm_r);
            let v_target = 0.5 * (vl + vr);
            let omega_target = (vr - vl) / 0.16;

            let driving = vl != 0.0 || vr != 0.0;
            if hard_stop || !driving {
                // 滑行/硬停:纵向按恒减速度滑行。实车 12-19 日志:0.43m/s 进场滑约 0.25m、1.1s 停住
                // ≈ 0.3 m/s²(`hard_stop` 发的是 CMD_STOP+CMD_BRAKE,实车减速度也就这么多,和控制器
                // 的 chase_brake_decel=0.28 一致)。旧台架用 τ=0.12s 指数衰减,0.4m/s 只滑 5cm,
                // 刹车能力被高估约 5 倍,`coast_will_land` 那条提前收油逻辑在台架里测不出真实效果。
                // 偏航仍按指数衰减(对照 180ms 盲转约 0.25rad 标定)。
                let dv = (COAST_DECEL_MPS2 * dt_s).min(self.v.abs());
                self.v -= dv * self.v.signum();
                let tau = if hard_stop { 0.12 } else { 0.18 };
                self.omega *= (-dt_s / tau).exp();
            } else {
                let tau = 0.11;
                let alpha = 1.0 - (-dt_s / tau).exp();
                self.v += (v_target - self.v) * alpha;
                self.omega += (omega_target - self.omega) * alpha;
            }

            // 精确刚体 2D 运动学：球在车体左手系 (+x 前, +y 左) 中的坐标为 (z, -y_lat)。
            // 车体右转 (omega < 0, phi = -omega*dt > 0) 时球相对车体逆时针旋转 +phi，y_lat 向 0 收敛。
            let z_next = self.z - self.v * dt_s;
            let phi = -self.omega * dt_s;
            let (sin_p, cos_p) = phi.sin_cos();
            let bx = z_next * cos_p - (-self.y_lat) * sin_p;
            let by = z_next * sin_p + (-self.y_lat) * cos_p;
            self.z = bx.max(0.03);
            self.y_lat = -by;
        }

        fn sense(&self, c_scale: f32, frame: u64) -> (f32, i32) {
            let z_true = self.z.max(0.04);
            let area_true = (c_scale / z_true).powi(2);
            let jitter_a = ((frame as f32 * 1.73).sin()) * 0.04 * area_true;
            let area = (area_true + jitter_a).max(0.0005);

            let angle = self.y_lat.atan2(z_true);
            let cx_true = 320.0 + 520.0 * angle;
            let jitter_x = ((frame as f32 * 2.41).cos()) * 3.0;
            let cx = (cx_true + jitter_x).clamp(10.0, 630.0) as i32;
            (area, cx)
        }
    }

    /// 模拟选项 B 完整组合：纵向 ChaseController + 横向三态转向 + 抓取门控 + 无进展看门狗。
    ///
    /// 转向、门控、看门狗全部调用实车的那一份决策函数（`robot::steer_decision` /
    /// `robot::grab_hold` / `robot::stuck_watch_check`），台架只负责物理与传感。此前台架自己
    /// 抄了一份简化版转向（没有斜坡限速、卡死加成按相位清零），第 11 次修改引入的原地死锁
    /// 在这里测不出来，实车却卡了 48 秒。
    #[allow(clippy::too_many_arguments)]
    fn run_option_b_sim(
        cfg: &Config,
        z0: f32,
        y0: f32,
        straight_stiction_pwm: f32,
        spin_stiction_pwm: f32,
        drop_frames: &[u64],
        outlier_frame: Option<u64>,
    ) -> (f32, f32, f32) {
        run_option_b_sim_for(
            cfg,
            z0,
            y0,
            straight_stiction_pwm,
            spin_stiction_pwm,
            drop_frames,
            outlier_frame,
            240,
            // 所有组合仿真统一用 12-19 实测标定的轮速曲线(膝点 = 该用例的直行静摩擦门限,斜率 0.013)。
            (straight_stiction_pwm, 0.013),
        )
    }

    /// 返回 `(触发抓取时的 z, 横向偏移, 触发时刻)`；跑满 `max_frames` 仍未触发则返回末态。
    /// `wheel` = (轮速膝点 %PWM, 斜率 m/s 每 %PWM),见 `CarSim::wheel_knee_pwm`。
    #[allow(clippy::too_many_arguments)]
    fn run_option_b_sim_for(
        cfg: &Config,
        z0: f32,
        y0: f32,
        straight_stiction_pwm: f32,
        spin_stiction_pwm: f32,
        drop_frames: &[u64],
        outlier_frame: Option<u64>,
        max_frames: u64,
        wheel: (f32, f32),
    ) -> (f32, f32, f32) {
        let mut robot = RobotState::default();
        run_option_b_sim_with(
            cfg,
            &mut robot,
            z0,
            y0,
            straight_stiction_pwm,
            spin_stiction_pwm,
            drop_frames,
            outlier_frame,
            max_frames,
            wheel,
        )
    }

    /// 同上,但沿用调用方的 `robot`:多次逼近之间保留底盘属性(学到的爬行指令)。
    #[allow(clippy::too_many_arguments)]
    fn run_option_b_sim_with(
        cfg: &Config,
        robot: &mut RobotState,
        z0: f32,
        y0: f32,
        straight_stiction_pwm: f32,
        spin_stiction_pwm: f32,
        drop_frames: &[u64],
        outlier_frame: Option<u64>,
        max_frames: u64,
        wheel: (f32, f32),
    ) -> (f32, f32, f32) {
        let mut robot = robot;
        let mut sim = CarSim {
            speed_scale: cfg.motor.speed_scale,
            min_speed: cfg.motor.min_speed,
            wheel_knee_pwm: wheel.0,
            wheel_gain: wheel.1,
            ..CarSim::new(z0, y0, straight_stiction_pwm, spin_stiction_pwm)
        };

        let t0 = Instant::now();
        let mut delay_q: Vec<(f32, i32)> = Vec::new();
        let dt = 0.055_f32;
        let mut final_time = 0.0;
        let mut prev_offset: Option<i32> = None;

        for frame in 0..max_frames {
            let now_s = frame as f32 * dt;
            final_time = now_s;
            // 实车按墙钟推进相位与驻留,仿真用同一条时间轴。
            let now = t0 + Duration::from_secs_f32(now_s);
            let (area_now, cx_now) = sim.sense(cfg.chassis.chase_dist_scale, frame);
            delay_q.push((area_now, cx_now));
            if delay_q.len() < 2 {
                continue;
            }
            let (area_meas, cx_meas) = delay_q.remove(0);

            if drop_frames.contains(&frame) {
                // 短漏检帧:实车 `handle_detections` 走预测保持分支并返回 None。
                if let Some(obs) = robot.chase.predict_miss(dt, cfg) {
                    if obs.z_hat < 0.24 {
                        for _ in 0..5 {
                            sim.step_physics(0, 0, true, dt / 5.0);
                        }
                    } else {
                        let lon = robot.chase.step_longitudinal(
                            &obs,
                            robot.gate.engaged,
                            robot.steer_allows_creep(),
                            cfg,
                        );
                        let (l, r, hs) = if lon.hard_stop {
                            (0, 0, true)
                        } else {
                            (lon.forward_cmd, lon.forward_cmd, false)
                        };
                        for _ in 0..5 {
                            sim.step_physics(l, r, hs, dt / 5.0);
                        }
                    }
                }
                prev_offset = None;
                continue;
            }

            let (area_use, cx_use) = if outlier_frame == Some(frame) {
                ((area_meas * 8.0).min(0.88), cx_meas)
            } else {
                (area_meas, cx_meas)
            };

            let obs = robot.chase.observe(area_use, dt, cfg);
            // 与实车 `handle_detections` 同序:先记真实速度,再推进门控(第14次修改)。
            track_real_speed(&mut robot, &obs, now);
            let hold = grab_hold(&mut robot, &obs, cx_use, 640, now, cfg);
            let engaged = robot.gate.engaged;
            let mut next_prev = Some(hold.offset);
            let mut lon_dbg = LongitudinalCmd::default();
            let (l, r, hs) = if engaged && hold.centered {
                if hold.fired {
                    if std::env::var_os("AKARS_SIM_TRACE").is_some() {
                        eprintln!(
                            "f={frame:3} t={now_s:5.2} FIRED z={:.3} y={:+.3} v={:+.3}",
                            sim.z, sim.y_lat, sim.v
                        );
                    }
                    return (sim.z, sim.y_lat, now_s);
                }
                (0, 0, true)
            } else if stuck_watch_check(&mut robot, &obs, hold.offset, now, cfg) {
                // 后退脉冲:实车是墙钟定时的 drive_for,仿真里按配置时长推进物理。
                let back = -cfg.chassis.backward_speed;
                let steps =
                    (cfg.chassis.stuck_backoff_ms as f32 / 1000.0 / (dt / 5.0)).ceil() as usize;
                for _ in 0..steps {
                    sim.step_physics(back, back, false, dt / 5.0);
                }
                next_prev = None;
                (0, 0, true)
            } else {
                let lon = robot
                    .chase
                    .step_longitudinal(&obs, engaged, robot.steer_allows_creep(), cfg);
                lon_dbg = lon;
                let (mut l, mut r, mut hs) = steer_decision(
                    &mut robot,
                    hold.offset,
                    prev_offset,
                    640,
                    obs.area_ema,
                    engaged,
                    lon,
                    now,
                    cfg,
                );
                // 实车 `servo_step_with_lon`:只有 engaged / 纵向硬停 / 大方位角对准才真正 hard_stop,
                // 其余零输出是 standby(滑行)。台架按同样的规则区分刹车与滑行。
                if hs && !(engaged || lon.hard_stop || aim_first(hold.offset, 640, &cfg.chassis)) {
                    (l, r, hs) = (0, 0, false);
                }
                (l, r, hs)
            };

            // `AKARS_SIM_TRACE=1 cargo test -- --nocapture <name>` 打出逐帧轨迹,用来对着实车日志调。
            if std::env::var_os("AKARS_SIM_TRACE").is_some() {
                eprintln!(
                    "f={frame:3} t={now_s:5.2} z={:.3} y={:+.3} v={:+.3} zh={:.3} ve={:+.3} cx={cx_use:4} off={:+5} ema={:.3} eng={engaged} ph={} fwd={:+3} st={:+3} L={l:+4} R={r:+4} hs={hs}",
                    sim.z,
                    sim.y_lat,
                    sim.v,
                    obs.z_hat,
                    obs.closing_speed,
                    hold.offset,
                    obs.area_ema,
                    robot.steer_phase_id(),
                    lon_dbg.forward_cmd,
                    lon_dbg.stiction_boost
                );
            }

            prev_offset = next_prev;
            for _ in 0..5 {
                sim.step_physics(l, r, hs, dt / 5.0);
            }
        }

        (sim.z, sim.y_lat, final_time)
    }

    #[test]
    fn option_b_1m_straight_high_stiction_lands_in_grab_window() {
        let cfg: Config =
            toml::from_str(include_str!("../akars.toml")).expect("akars.toml 应能解析");
        let z_grab = cfg.chassis.chase_dist_scale / cfg.grab.grab_area.sqrt();
        let (z, y, t) = run_option_b_sim(&cfg, 1.00, 0.0, 15.5, 21.5, &[], None);
        assert!(
            (z_grab - 0.020..=z_grab + 0.010).contains(&z),
            "1m 直线+高静摩擦应稳停入抓球窗口({z_grab:.3}m): z={z:.3}m y={y:.3}m t={t:.2}s"
        );
        assert!(y.abs() < 0.02, "直线应几乎零偏航: y={y:.3}m");
        // 台架按 12-19 实测标定后(cmd 80 ≈ 0.6 m/s、滑行减速度 0.3 m/s²),制动包络内 1m 约 4.6s。
        assert!(t < 5.5, "1m 闭环追球耗时应明显缩短: t={t:.2}s");
    }

    #[test]
    fn option_b_lateral_offset_recovers_even_above_spin_stiction() {
        let cfg: Config =
            toml::from_str(include_str!("../akars.toml")).expect("akars.toml 应能解析");
        let z_grab = cfg.chassis.chase_dist_scale / cfg.grab.grab_area.sqrt();
        for y0 in [0.15_f32, -0.15, 0.25] {
            let (z, y, t) = run_option_b_sim(&cfg, 1.00, y0, 15.5, 22.0, &[], None);
            assert!(
                (z_grab - 0.020..=z_grab + 0.020).contains(&z),
                "偏置 y0={y0} 应稳停入抓球窗口({z_grab:.3}m): z={z:.3}m y={y:.3}m t={t:.2}s"
            );
            assert!(
                y.abs() < 0.025,
                "偏置 y0={y0} 即使原地转静摩擦高达 22% PWM 也应居中不卡死: y={y:.3}m"
            );
        }
    }

    #[test]
    fn option_b_handles_dropouts_and_outlier_without_pushing_ball() {
        let cfg: Config =
            toml::from_str(include_str!("../akars.toml")).expect("akars.toml 应能解析");
        let z_grab = cfg.chassis.chase_dist_scale / cfg.grab.grab_area.sqrt();
        let (z, y, _) = run_option_b_sim(&cfg, 1.00, 0.05, 15.5, 21.5, &[40, 41, 42], Some(22));
        assert!(
            (z_grab - 0.020..=z_grab + 0.015).contains(&z),
            "短漏检+单帧野值不能触发顶球({z_grab:.3}m): z={z:.3}m y={y:.3}m"
        );
    }

    #[test]
    fn alpha_beta_adaptive_gate_does_not_false_trigger_at_1m() {
        let mut f = AlphaBeta1D::default();
        f.update(1.00, 0.055, 0.55, 0.12, 0.18, 0.35, 1.2);
        // 1m 远处 ±0.16m（约 ±12% 面积框抖动）不应误判成野值
        let (_, _, out) = f.update(1.16, 0.055, 0.55, 0.12, 0.18, 0.35, 1.2);
        assert!(!out, "1m 处正常框抖动不应误杀");
        // 0.65m 超大跳变应被拦截
        let (_, _, out2) = f.update(0.40, 0.055, 0.55, 0.12, 0.18, 0.35, 1.2);
        assert!(out2, "超大跳变仍应拦截");
    }

    #[test]
    fn option_b_does_not_stall_3mm_before_grab_line() {
        let cfg: Config =
            toml::from_str(include_str!("../akars.toml")).expect("akars.toml 应能解析");
        let z_grab = cfg.chassis.chase_dist_scale / cfg.grab.grab_area.sqrt();
        let z_start = z_grab + 0.003;
        let (z, y, t) = run_option_b_sim(&cfg, z_start, 0.0, 17.0, 21.5, &[], None);
        assert!(
            z <= z_grab + 0.001,
            "停在抓球线前 3mm({z_start:.3}m)时也必须破静摩擦进入抓球区({z_grab:.3}m): z={z:.3}m y={y:.3}m t={t:.2}s"
        );
        assert!(
            t < 1.5,
            "3mm 补走破静摩擦应在 1.5s 内完成，绝不能再卡 32 秒: t={t:.2}s"
        );
    }

    #[test]
    fn option_b_does_not_stall_on_19pct_floor_stiction() {
        let cfg: Config =
            toml::from_str(include_str!("../akars.toml")).expect("akars.toml 应能解析");
        let z_grab = cfg.chassis.chase_dist_scale / cfg.grab.grab_area.sqrt();
        // 实测场地静摩擦高达 ~19% PWM（旧版 u_cap=15 只有 17.7% PWM，在此锁死 30 秒）
        let (z_far, y_far, t_far) = run_option_b_sim(&cfg, 1.00, 0.0, 19.0, 22.0, &[], None);
        assert!(
            (z_grab - 0.020..=z_grab + 0.012).contains(&z_far),
            "19% 高静摩擦 1m 直线必须稳停入抓球窗口({z_grab:.3}m): z={z_far:.3}m y={y_far:.3}m t={t_far:.2}s"
        );
        assert!(
            t_far < 6.5,
            "19% 高静摩擦 1m 直线不应超时: z={z_far:.3}m y={y_far:.3}m t={t_far:.2}s (z_grab={z_grab:.3}m)"
        );

        // 近距停在抓球线前 15mm（实测最常卡死的区间）：必须迅速破冰进入抓球区
        let z_near = z_grab + 0.015;
        let (z_end, y_end, t_near) = run_option_b_sim(&cfg, z_near, 0.0, 19.0, 22.0, &[], None);
        assert!(
            z_end <= z_grab + 0.005 && z_end >= z_grab - 0.025,
            "19% 高静摩擦近距 15mm({z_near:.3}m)必须破冰进入抓球区({z_grab:.3}m): z={z_end:.3}m y={y_end:.3}m t={t_near:.2}s"
        );
        assert!(
            t_near < 2.5,
            "19% 高静摩擦近距 15mm 破冰应在 2.5s 内完成: t={t_near:.2}s"
        );
    }

    #[test]
    fn alpha_beta_recovers_after_two_consistent_frames_following_step_change() {
        let mut f = AlphaBeta1D::default();
        f.update(1.0, 0.055, 0.55, 0.12, 0.18, 0.35, 1.2);
        let (_, _, suppressed) = f.update(0.2, 0.055, 0.55, 0.12, 0.18, 0.35, 1.2);
        assert!(suppressed);
        f.update(0.2, 0.055, 0.55, 0.12, 0.18, 0.35, 1.2);
        let (p, _, suppressed3) = f.update(0.2, 0.055, 0.55, 0.12, 0.18, 0.35, 1.2);
        assert!(!suppressed3);
        assert!((p - 0.2).abs() < 0.15);
    }

    /// 原地转脉冲帧(allow_stiction_creep = false)期间,近距爬行指令保持不清零:
    /// 球偏离车道时相位每 3 帧循环一次,清零会让爬行指令永远停在起步档(实测原地死锁 18~22 秒)。
    #[test]
    fn stiction_feedforward_holds_during_turn_frames() {
        let cfg: Config =
            toml::from_str(include_str!("../akars.toml")).expect("akars.toml 应能解析");
        let mut ctrl = ChaseController::new();
        let z_grab = cfg.chassis.chase_dist_scale / cfg.grab.grab_area.sqrt();
        // 车静止在抓球线前 2cm 处:连续直道帧"没动"让爬行指令起步。
        let area = (cfg.chassis.chase_dist_scale / (z_grab + 0.02)).powi(2);
        let mut obs = ctrl.observe(area, 0.055, &cfg);
        let mut last = 0;
        for _ in 0..8 {
            last = ctrl.step_longitudinal(&obs, false, true, &cfg).forward_cmd;
            obs = ctrl.observe(area, 0.055, &cfg);
        }
        assert!(last >= 12, "静止 8 帧后爬行指令应已发出,got {last}");
        // 转向脉冲帧:指令原值保持,不清零也不累加。
        for _ in 0..6 {
            let lon = ctrl.step_longitudinal(&obs, false, false, &cfg);
            assert_eq!(lon.forward_cmd, last, "原地转脉冲帧不得清零爬行指令");
            obs = ctrl.observe(area, 0.055, &cfg);
        }
    }

    /// 近距爬行指令是底盘属性:学到了就跨 reset 保留,下一次从静止起步直接用它,不必从头逐档试。
    #[test]
    fn creep_command_is_remembered_across_resets() {
        let cfg: Config =
            toml::from_str(include_str!("../akars.toml")).expect("akars.toml 应能解析");
        let z_grab = cfg.chassis.chase_dist_scale / cfg.grab.grab_area.sqrt();
        // 车静止在抓球线前 2cm。
        let area = (cfg.chassis.chase_dist_scale / (z_grab + 0.02)).powi(2);
        let mut ctrl = ChaseController::new();
        let mut obs = ctrl.observe(area, 0.055, &cfg);
        let mut first = 0;
        for _ in 0..12 {
            first = ctrl.step_longitudinal(&obs, false, true, &cfg).forward_cmd;
            obs = ctrl.observe(area, 0.055, &cfg);
        }
        assert!(first >= 12, "静止 12 帧后爬行指令应已发出,got {first}");
        // 抓完/reset 之后:车靠记住的指令爬起来了(速度读数 0.02 m/s)→ 指令保持,不再往上加。
        ctrl.reset();
        let moving = ChaseObservation {
            z_hat: z_grab + 0.02,
            closing_speed: 0.02,
            ..ChaseObservation::default()
        };
        let mut again = 0;
        for _ in 0..12 {
            again = ctrl.step_longitudinal(&moving, false, true, &cfg).forward_cmd;
        }
        assert_eq!(again, first, "reset 之后应直接沿用记住的爬行指令");
    }

    /// 12-19 实测死锁场景:空抓后球停在抓球区外 1~2.5cm、偏向一侧(画面里偏 70~210px),车已静止。
    /// 当天实测静摩擦门限:直行 20.5% PWM 不动、原地转 26% 不动(29.4% 才转得动)。
    /// 旧逻辑在这里原地循环 `L=-7 R=+7` / `L=R=9`,18~22 秒不动;新逻辑必须把球对正、爬进去并触发抓取。
    #[test]
    fn option_b_escapes_measured_off_center_deadlock() {
        let cfg: Config =
            toml::from_str(include_str!("../akars.toml")).expect("akars.toml 应能解析");
        let z_grab = cfg.chassis.chase_dist_scale / cfg.grab.grab_area.sqrt();
        for (z0, y0) in [(0.150_f32, 0.064_f32), (0.125, 0.017), (0.117, 0.041)] {
            let (z, y, t) = run_option_b_sim_for(&cfg, z0, y0, 21.0, 27.5, &[], None, 240, (21.0, 0.013));
            assert!(
                (z_grab - 0.030..=z_grab + 0.005).contains(&z),
                "偏置近距死锁场景(z0={z0:.3} y0={y0:.3})应进入抓球区({z_grab:.3}m): z={z:.3}m y={y:.3}m t={t:.2}s"
            );
            assert!(t < 5.0, "偏置近距死锁场景应在 5s 内触发抓取: t={t:.2}s");
        }
    }

    /// 学到的近距爬行指令跨抓取保留:第二次从同样的偏置近距起步,不必再逐档试,明显更快。
    #[test]
    fn learned_creep_command_speeds_up_second_approach() {
        let cfg: Config =
            toml::from_str(include_str!("../akars.toml")).expect("akars.toml 应能解析");
        let mut robot = RobotState::default();
        let sim = |robot: &mut RobotState| {
            run_option_b_sim_with(
                &cfg,
                robot,
                0.150,
                0.064,
                21.0,
                27.5,
                &[],
                None,
                240,
                (21.0, 0.013),
            )
        };
        let (z1, _, t1) = sim(&mut robot);
        robot.begin_chase();
        let (z2, y2, t2) = sim(&mut robot);
        assert!(t2 < t1 - 0.3, "第二次逼近应明显更快: 首次 {t1:.2}s,再次 {t2:.2}s");
        // 到线后先等车停稳 300ms 再下爪(第 13 次修改),所以上限随之放宽 0.3s。
        assert!(t2 < 2.8, "学过一次之后 4cm 偏置近距逼近应在 2.8s 内触发: t={t2:.2}s");
        assert!(
            (0.081..=0.116).contains(&z2) && (0.081..=0.116).contains(&z1),
            "两次都应停在抓球窗口(0.111m)内: z1={z1:.3}m z2={z2:.3}m y2={y2:.3}m"
        );
    }

    /// 静摩擦门限随电池/地面漂移:爬行律要在"门限更低(电池更满)"和"门限更高(电量更低)"两侧都把车
    /// 停进抓球窗口,而不是冲进"太近"一侧。门限 = (直行 %PWM, 原地转 %PWM),轮速膝点取直行门限。
    #[test]
    fn creep_lands_in_grab_window_across_stiction_levels() {
        let cfg: Config =
            toml::from_str(include_str!("../akars.toml")).expect("akars.toml 应能解析");
        let z_grab = cfg.chassis.chase_dist_scale / cfg.grab.grab_area.sqrt();
        let z_too_close = cfg.chassis.chase_dist_scale / cfg.grab.grab_area_max.sqrt();
        for (straight, spin) in [
            (17.0_f32, 22.0_f32),
            (19.0, 24.0),
            (21.0, 27.5),
            (22.4, 29.0),
            (23.0, 30.0),
        ] {
            let (z, y, t) = run_option_b_sim_for(
                &cfg,
                0.150,
                0.064,
                straight,
                spin,
                &[],
                None,
                240,
                (straight, 0.013),
            );
            assert!(
                z > z_too_close + 0.001 && z <= z_grab + 0.005,
                "门限({straight}%,{spin}%)下应停在抓球窗口内而不是太近({z_too_close:.3}~{z_grab:.3}m): z={z:.3}m y={y:.3}m t={t:.2}s"
            );
            assert!(t < 6.0, "门限({straight}%,{spin}%)下应在 6s 内触发: t={t:.2}s");
        }
    }

    /// 原地转门限高于基础脉冲(29.5% > 28.7%)时,靠跨脉冲保持的卡死加成把幅值顶上去。
    #[test]
    fn option_b_pivot_boost_beats_higher_spin_stiction() {
        let cfg: Config =
            toml::from_str(include_str!("../akars.toml")).expect("akars.toml 应能解析");
        let z_grab = cfg.chassis.chase_dist_scale / cfg.grab.grab_area.sqrt();
        let (z, y, t) = run_option_b_sim_for(
            &cfg,
            0.150,
            0.064,
            21.0,
            29.5,
            &[],
            None,
            240,
            (21.0, 0.013),
        );
        assert!(
            (z_grab - 0.030..=z_grab + 0.005).contains(&z),
            "原地转门限高于基础脉冲时也应靠加成转起来({z_grab:.3}m): z={z:.3}m y={y:.3}m t={t:.2}s"
        );
        assert!(t < 6.0, "门限 29.5% 时应在 6s 内触发抓取: t={t:.2}s");
    }

    /// 大方位角先原地对准再走:球在 24° 外 0.335m 处(12-19 第一次逼近的起点,画面偏 -234px)。
    /// 旧行驶修正追不上这个方位角,车一路直冲到球侧旁 0.14m 处才停下,随后原地死锁。
    #[test]
    fn option_b_aims_before_driving_for_large_bearing() {
        let cfg: Config =
            toml::from_str(include_str!("../akars.toml")).expect("akars.toml 应能解析");
        let z_grab = cfg.chassis.chase_dist_scale / cfg.grab.grab_area.sqrt();
        let (z, y, t) = run_option_b_sim_for(
            &cfg,
            0.335,
            -0.149,
            21.0,
            27.5,
            &[],
            None,
            240,
            (21.0, 0.013),
        );
        assert!(
            (z_grab - 0.030..=z_grab + 0.005).contains(&z),
            "大方位角应先对准再走并进入抓球区({z_grab:.3}m): z={z:.3}m y={y:.3}m t={t:.2}s"
        );
        assert!(y.abs() < 0.02, "大方位角逼近后应基本对正: y={y:.3}m");
        assert!(t < 6.0, "大方位角逼近应在 6s 内触发抓取: t={t:.2}s");
    }
}
