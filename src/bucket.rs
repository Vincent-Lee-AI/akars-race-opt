//! 彩色桶识别 + 「抓起来 → 找桶 → 放进去」的状态机。**默认目标是蓝色**
//! (`[bucket] bucket_color`,预设表见 `color_preset`)。
//!
//! 移植自 /tmp/aka-rk3588（同类小车的 C++ 实现）：
//!   - 检测器：`test_cmds.cpp:458-704`（`_rgb2hsv` / `_is_red` / `_find_red_boxes`）
//!   - 状态机：`tennis.cpp:329-441`（FIND_BUCKET / APPROACH_BUCKET）+ `:340-361`（DEPOSIT）
//!
//! 四处与参考**故意不同**，原因写在各处的注释里：
//!   1. 检测跑在**色度网格**上（320×240），不是全分辨率 RGB —— 零拷贝路径下用户态
//!      根本没有像素，只有 ioctl 4 拷回来的 I420/I422。颜色本来就只在色度里，
//!      而面积比是尺度无关的，所以 0.90 / 0.70 这些阈值原值就可用。
//!   2. `BUCKET_SEARCH_SPD` 用 24（本仓库 `IDLE_SPEED`）而不是参考的 12 ——
//!      12 映射后 PWM 约 20%，低于 `robot.rs` 注释里实测的"下单但车不动"线。
//!   3. 趋近用**独立的连续比例差速**，不接 `robot.rs` 的 `servo_step` —— 参考就是连续
//!      比例；我们的球道因为连续修正会摆头才改成脉冲+静置（见 `robot.rs:98-128`）。
//!      桶是静止大目标、末端还有 350ms 硬刹托底，所以这里回归连续控制，且完全隔离在
//!      本模块内，不会渗进追球逻辑。但接线极性补偿是共享的：左右方向同样过
//!      `[chassis] turn_reverse`，和追球/丢球搜索/找桶旋转同源，不然轮子通道反接的
//!      底盘在追桶时会左右反向。
//!   4. 舵机角度不搬（两边标定不同），只搬时序。
//!   5. **目标色可配**:参考写死红色,我们用蓝色。颜色判据(色相窗口 + S/V 下限 + 早退
//!      用的色度平面)全部收在 `color_preset` 这张预设表里,配置文件只写颜色名
//!      (`[bucket] bucket_color = "blue"`);其余代码颜色无关,加一种颜色只加一行。

use crate::arm::Arm;
use crate::camera::PlanarFormat;
use crate::config;
use crate::motor::Motor;
use std::time::{Duration, Instant};

// ── 趋近参数的**内置默认值**（与参考同名同值）─────────────────────────────
//
// 下列常量全部可以通过配置文件 `[bucket]` 段覆盖（`config::BucketConfig`）。
// 这里只留默认值，作为单一真值来源：`config.rs` 的默认值直接取这些常量，
// 所以配置文件缺项时行为与硬编码时代完全一致，改参数则不用重编译。

/// 桶面积比 ≥ 此值 → 够近，可以放球。
pub(crate) const BUCKET_AREA_DEPOSIT: f32 = 0.90;
/// 桶面积比 ≥ 此值 → 进入制动区，降到蠕行速度（避免撞桶）。
pub(crate) const BUCKET_AREA_BRAKE: f32 = 0.70;
pub(crate) const BUCKET_APPROACH_SPD: i32 = 25;
/// 制动区（面积 ≥ 0.70）的蠕行速度。
///
/// **不能照抄参考的 5**。参考写 5，但它的 `min_speed` 同样是 15，所以 5 映射后只有
/// 15% PWM —— 而本车实测"推得动整车"的下限是 26%（速度 20，见 `MIN_MOVING_SPEED`）。
/// 5 只有下限的六成，车原地不动；不动则面积不涨，于是永远卡在 0.70~0.89 出不去。
/// 参考那边多半也没真跑进过制动区。
///
/// 取 22：高于下限且留一点余量，又明显低于趋近档 25，两级才还有意义。
pub(crate) const BUCKET_BRAKE_SPD: i32 = 22;
/// 实测能推得动整车的最低速度档。低于它 PWM 过不了静摩擦，车"看着在下令、不动"
/// （来源：`robot.rs` 接近速度分级那段的实测结论，值 20 → 26% PWM）。
/// 这条是**护栏不是参数**：不顺配置文件下发，两级速度都按它钳制（见 `approach_speeds`）。
const MIN_MOVING_SPEED: i32 = 20;

/// 两级趋近速度的加载期归一化。
///
/// 踩过这个坑：参考的制动档 5 映射后只有 15% PWM，车在制动区里根本不动，而面积又不会
/// 再涨，于是永远卡在 0.70~0.89 —— 场上表现为"靠近桶就站住"。
/// 这几个值原本用编译期断言锁死（谁调回去都过不了编译）；参数外置到配置文件之后编译期
/// 看不到取值，所以改成在这里钳制：两档都抬到能推动整车的下限，制动档不超过趋近档。
fn approach_speeds(cfg: &config::BucketConfig) -> (i32, i32) {
    let approach = cfg.approach_speed.clamp(MIN_MOVING_SPEED, 100);
    let brake = cfg.brake_speed.clamp(MIN_MOVING_SPEED, approach);
    (approach, brake)
}

/// 转向增益：bias = K × 偏差 / 半宽，夹在 ±MAX_BIAS。
pub(crate) const BUCKET_K_TURN: f32 = 20.0;
pub(crate) const BUCKET_MAX_BIAS: i32 = 8;
/// 中心死区（全分辨率像素）。注意它比追球的死区紧得多：桶是大目标，不需要亚像素级对准。
pub(crate) const BUCKET_CENTER_DEAD_ZONE: i32 = 15;
/// 找不到桶时原地右转的速度。**故意不用参考的 12**，见文件头注释。
pub(crate) const BUCKET_SEARCH_SPD: i32 = 24;
/// 趋近中连续多少帧看不到桶 → 退回搜索。
pub(crate) const BUCKET_LOST_FRAMES: i32 = 10;
/// 连续多少帧看到桶 → 确认（防抖）。
pub(crate) const BUCKET_CONFIRM_CNT: i32 = 3;
/// 放球前的硬刹时长。参考在停车前整段 `motor.brake()`，我们分帧重发。
pub(crate) const BUCKET_BRAKE_MS: u64 = 350;
/// 松爪后等舵机走完，再让机械臂归位。
pub(crate) const BUCKET_DEPOSIT_MS: u64 = 500;
/// 归位后等一小会儿再回追球，别让底盘在手臂还在摆的时候就起步。
pub(crate) const BUCKET_HOME_MS: u64 = 100;
/// 放完球后的**倒退时长**（ms）。车头此刻几乎贴着桶，不退就直接“原地旋转找球”，
/// 车身一扫就扫到桶壁。
///
/// 这里只求“退开一点”，不要求停准 —— 所以按帧推进的定时相就够用，不走抓球那个
/// 跑满墙钟的后退脉冲（那个是为了退准）。0 = 不退（旧行为）。速度不给新参数，
/// 直接用 `[chassis] backward_speed`：和“抓球时太近先退”是同一个物理动作。
pub(crate) const BUCKET_DEPOSIT_BACKOFF_MS: u64 = 300;
/// 连通域的最小面积（**全分辨率像素数**，色度网格上按采样率折算）。
pub(crate) const BUCKET_MIN_AREA_FULLRES: i32 = 1000;

// ── 第13次修改:对正再贴桶 + 定点扫桶 ──────────────────────────────────────
// 贴桶时爪子离桶沿只有约 1cm 余量,斜着进去必然挂沿/把桶顶偏(12-19 下午:一次趋近桶心偏了
// 138px 仍直冲,推着桶走了 4 秒;一次从侧后方贴桶,松爪后机械臂被桶沿带住)。所以桶面积比
// ≥ 此值(约 0.6m 内)且桶心偏离中线超过 `BUCKET_ALIGN_TOL_PX` 时,先停住、原地转脉冲把桶心
// 对到中线,再直线趋近。超时/次数用尽就按现状继续(不许它在桶前原地磨蹭)。
const BUCKET_ALIGN_AREA: f32 = 0.20;
/// 到了这个面积(约 40cm 内)就不再原地转:举着球的爪子在车头前十几厘米,贴着桶转会被桶沿碰掉。
const BUCKET_ALIGN_MAX_AREA: f32 = 0.40;
const BUCKET_ALIGN_TOL_PX: i32 = 40;

// ── 第14次修改(12-19 晚 3×6 分钟):对正要"准",不只是"能到" ─────────────────────
// 逐帧日志里原地对正的同一档脉冲:60ms 有时转 6°、有时转 14°;155ms 一发转了 35°,紧跟着的反向
// 脉冲却几乎不动(静摩擦 + 余转),偏差 −200→+113→+166 这样一来一回要 3~6 拍才收敛,偶发超时。
// 改成闭环小步:
//   1. 转速用追球原地转那一档(`[chassis] turn_pulse_speed`,实测"确定能转起来"的最低档),转不动逐发加成;
//   2. 每发之后等读数连续两帧稳定再量(余转 ~2~6°);
//   3. 时长按"上一发实际转了多少"(学到的增益)反推,只转剩余偏差的 85%,不过冲。
/// 增益初值(px/ms,按"真正在转的时长"计,见 `BUCKET_ALIGN_DEAD_MS`):cmd 26 实测约 107°/s,
/// 画面中线附近约 9.4px/°,即约 1.0px/ms;先按八折起算,第一发之后就用实测值。
const BUCKET_ALIGN_GAIN_PX_PER_MS: f32 = 0.8;
const BUCKET_ALIGN_GAIN_MIN: f32 = 0.2;
const BUCKET_ALIGN_GAIN_MAX: f32 = 2.0;
/// 每发只转剩余偏差的这个比例:宁多一发小步,不过冲。
const BUCKET_ALIGN_AIM_FRAC: f32 = 0.85;
/// 第16次修改:原地转从静止起转有约 57ms 死区(12-19 对正脉冲实测:220ms 转 17.4°、161ms 转 11.1°),
/// 时长 = 死区 + 剩余偏差 / 增益;不足死区的脉冲(12-20 实测连打 6 发 50ms)只会空转、把时间耗光。
const BUCKET_ALIGN_DEAD_MS: u64 = 57;
const BUCKET_ALIGN_MIN_MS: u64 = 80;
const BUCKET_ALIGN_MAX_MS: u64 = 220;
/// 脉冲后的静置:最短(等余转),之后还要读数连续两帧稳定;最长兜底。
const BUCKET_ALIGN_SETTLE_MS: u64 = 300;
const BUCKET_ALIGN_SETTLE_MAX_MS: u64 = 700;
const BUCKET_ALIGN_STABLE_PX: i32 = 12;
const BUCKET_ALIGN_MAX_PIVOTS: u8 = 6;
const BUCKET_ALIGN_TIMEOUT_MS: u64 = 5000;
/// 一发之后偏差至少变了这么多像素才算"转起来了";没变就在转速上加一档(封顶见 `PIVOT_STALL_BOOST_MAX`)。
const BUCKET_ALIGN_STALL_PX: i32 = 15;
const BUCKET_ALIGN_STALL_STEP: i32 = 4;
const BUCKET_ALIGN_SPEED_MAX: i32 = 40;
/// 贴近阶段(面积 ≥ 此值,约 25cm 内)桶框开始出画、桶心读数不可靠,而比例差速还会按它大幅摆:
/// 这时不再追桶心,差速只留 ±BUCKET_LOCK_BIAS 的微调,车头按对正时的朝向直线贴上去。
const BUCKET_LOCK_AREA: f32 = 0.33;
const BUCKET_LOCK_BIAS: i32 = 2;
/// 远桶(面积比 < 此值,约 1.3m 外)行驶中检不出、停住才检出(12-19 晚第 1 轮:面积 0.015 的桶
/// 一开动就连丢 7~11 帧,一次找桶 54 秒)。这么远就"走一拍、停一拍":照上一眼的偏差盲走一拍,
/// 停稳看两帧再修方向。慢一点,但每一拍都在靠近,不会走走停停原地耗。
const BUCKET_FAR_AREA: f32 = 0.028;
const BUCKET_FAR_DRIVE_MS: u64 = 400;
const BUCKET_FAR_LOOK_MS: u64 = 200;
const BUCKET_FAR_LOOK_FRAMES: u8 = 2;
/// 找桶满一圈没见桶:倒一下再扫(第 15 次修改:一圈按 13 拍算才够一整圈;倒车的方向正是背离
/// 球、朝向来时的桶,桶远出检出距离时倒一下就进了视野)。
const BUCKET_SCAN_TURNS_BEFORE_MOVE: u16 = 1;
const BUCKET_SCAN_REVERSE_MS: u64 = 800;

// ── 第16次修改(12-20 两轮 6 分钟:室内光 / 瓷砖+阳光):该投就投 ──────────────────────
// 根因:近距颜色门限(面积比 ≥ 0.58 起要 G ≤ 65、B ≤ 55)把贴近的真桶判掉 —— 阳光下实测 G 69~90、
// B 87~100,而投桶线是 0.65。车贴近到 0.58 就"丢",旧逻辑立刻刹住、数满 10 帧退回搜索;车一停
// (或转一拍)又看见,再走 3~5 帧又丢:瓷砖+阳光下两趟各循环 17 次(每趟白耗 30 秒以上),室内光也
// 出现过 3 次。颜色门限见 `near_red`;这里兜底"已经贴到桶前才丢"的情形:本趟逼近中见过面积比 ≥
// `BUCKET_CLOSE_AREA`,之后再丢不停车、按制动档直走继续贴上去(桶就在跟前,丢多半是太近出画/
// 颜色门限);盲走这么久还看不到就直接开爪。
// 时长按墙钟不按帧数:调试模式一帧 130~260ms、比赛模式快得多。实测贴桶段车速约 0.12~0.25m/s,
// 0.45 → 0.65 还差 4.6cm,700ms 按慢速算也够走过去;还没贴近就丢的仍走旧的"刹住、数满宽限帧重找"。
const BUCKET_CLOSE_AREA: f32 = 0.45;
const BUCKET_CLOSE_BLIND_MS: u64 = 700;

/// 调参开关：AKARS_BUCKET_LOG=1 时每帧打印桶状态机的决策（默认关）。
fn bucket_log() -> bool {
    std::env::var("AKARS_BUCKET_LOG").is_ok()
}

/// 全局转向极性：`[chassis] turn_reverse` 置 true 时镜像左右，与追球修正/
/// 丢球搜索共用同一份接线补偿。抓取盲转不吃本开关（看 `grab_turn_direction`）。
fn turn_polarity() -> i32 {
    if config::get().chassis.turn_reverse {
        -1
    } else {
        1
    }
}

// ── 检测器 ────────────────────────────────────────────────────────────────

/// 一个目标色连通域的包围盒。**`x, y` 是左上角**（沿用参考 `BucketBox` 的约定）——
/// 不要套用 `detector::Box2d` 的中心约定，两边含义相反。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BucketBox {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
    pub area: i32,
}

/// 检测结果。坐标已换算回**全分辨率 640×480 坐标系**，这样下游的控制常数
/// （死区 15px、半宽 320、K_TURN）与参考逐字一致，不用重新标定。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BucketResult {
    /// 最大连通域的采样数 / 色度网格面积。与"全分辨率目标色像素占比"等价：
    /// 分子分母同时被采样率除，比值不变。
    pub area_ratio: f32,
    pub cx: i32,
    pub cy: i32,
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
    /// 连通域实心度（填充率 `area / (w*h)`，0~1）。
    pub fill_ratio: f32,
    /// 命中区域像素的均值 `(R, G, B)` 与 `(H, S, V)`（黑匣子 X 射线诊断用）。
    pub mean_rgb: (u8, u8, u8),
    pub mean_hsv: (i32, i32, i32),
}

/// 色度网格的布局：告诉检测器该去哪里读 U/V、每个采样点覆盖多大的亮度块。
#[derive(Clone, Copy, Debug)]
struct ChromaLayout {
    cw: i32,
    ch: i32,
    /// 每个采样点横向/纵向覆盖的全分辨率像素数（I420 是 2×2，I422 是 2×1）。
    sx: i32,
    sy: i32,
    u_off: usize,
    v_off: usize,
}

impl ChromaLayout {
    fn for_format(planar: PlanarFormat, w: i32, h: i32) -> Self {
        let luma = w as usize * h as usize;
        match planar {
            // Y 满分辨率 + U/V 各 1/4（横纵都减半）。
            PlanarFormat::I420 => Self {
                cw: w / 2,
                ch: h / 2,
                sx: 2,
                sy: 2,
                u_off: luma,
                v_off: luma + luma / 4,
            },
            // Y 满分辨率 + U/V 横向减半、纵向不减。
            PlanarFormat::I422 => Self {
                cw: w / 2,
                ch: h,
                sx: 2,
                sy: 1,
                u_off: luma,
                v_off: luma + luma / 2,
            },
        }
    }

    fn sample_count(&self) -> usize {
        (self.cw * self.ch) as usize
    }

    /// 全分辨率像素数 → 色度网格采样数（向下取整，宁可严一点）。
    fn min_area_chroma(&self, fullres: i32) -> i32 {
        (fullres / (self.sx * self.sy)).max(1)
    }
}

/// 在一帧平面 YUV 里找最大的目标色连通域；找不到返回 `None`。
///
/// `min_area_fullres` 用**全分辨率像素数**表达（与参考的 `min_area=1000` 同量纲），
/// 内部按采样率折算到色度网格。
pub fn detect_bucket(
    frame: &[u8],
    width: i32,
    height: i32,
    planar: PlanarFormat,
    min_area_fullres: i32,
) -> Option<BucketResult> {
    if width <= 0 || height <= 0 {
        return None;
    }
    let layout = ChromaLayout::for_format(planar, width, height);
    let needed = layout.v_off + layout.sample_count();
    if frame.len() < needed {
        return None;
    }

    let mask = build_color_mask(frame, width, &layout);
    let boxes = find_boxes(
        &mask,
        layout.cw,
        layout.ch,
        layout.min_area_chroma(min_area_fullres),
    );
    let sample_count = layout.sample_count().max(1) as f32;
    let color = config::get().bucket.bucket_color;
    // 结合 31×28cm 塑料桶的外形/实心度与实测连通域纯红均值挑出最佳候选：
    // 剔除贯穿全屏宽的围挡/地板横带、非纯正满屏泛红、沉底扁条、散碎图案与低饱和粉灰背景。
    let best = boxes
        .iter()
        .filter_map(|b| {
            let area_ratio = b.area as f32 / sample_count;
            if !bucket_shape_valid(b, area_ratio, width, height, layout.sx, layout.sy) {
                return None;
            }
            let (mean_rgb, mean_hsv) =
                sample_box_color(frame, width as usize, &layout, &mask, b);
            if !bucket_color_valid(mean_rgb, mean_hsv, area_ratio, color) {
                return None;
            }
            Some((b, mean_rgb, mean_hsv))
        })
        .max_by_key(|(b, _, _)| b.area)?;

    let (best, mean_rgb, mean_hsv) = best;
    // 色度网格坐标 → 全分辨率坐标（横向恒定 ×2；纵向 I420 是 ×2、I422 是 ×1）。
    let x = best.x * layout.sx;
    let y = best.y * layout.sy;
    let w = best.w * layout.sx;
    let h = best.h * layout.sy;
    let area_ratio = best.area as f32 / sample_count;
    let fill_ratio = best.area as f32 / ((best.w * best.h).max(1) as f32);
    Some(BucketResult {
        area_ratio,
        cx: x + w / 2,
        cy: y + h / 2,
        x,
        y,
        w,
        h,
        fill_ratio,
        mean_rgb,
        mean_hsv,
    })
}

/// 31×28cm 实心正红塑料桶的强硬几何外形校验（全分辨率 640×360 像素口径）：
/// - 实心度（填充率 `area / (w*h)`）≥ 0.50：剔除散碎围挡图案、镂空条纹与噪点；
/// - 紧凑长宽比 `w/h ∈ [0.55, 2.00]`：贴合 31×28cm 桶在远近各距离的真实投影；
/// - 全屏横带与满屏泛红围挡一刀切：
///   1) 左右同时贴边（`x ≤ 8 && x+w ≥ width-8`）在 `area < 0.62` 时直接剔除；
///   2) 四边同时贴边（满屏 `(0,0,640,360)`）仅在极近贴桶 `area ≥ 0.88 && fill ≥ 0.90` 时放行
///      （实测 3/3 满屏真投桶均为 `area=0.998..1.000, fill=1.00`，而 Run 1 全部 7 次误投围挡
///      均为 `area=0.629..0.787, fill=0.63..0.79`）；
///   3) 沉底极扁（`y+h ≥ height-6 && w > 2.2*h`）直接剔除。
fn bucket_shape_valid(
    b: &BucketBox,
    area_ratio: f32,
    full_w: i32,
    full_h: i32,
    sx: i32,
    sy: i32,
) -> bool {
    let bbox_area = (b.w * b.h).max(1) as f32;
    let fill = b.area as f32 / bbox_area;
    if fill < 0.50 {
        return false;
    }
    let x = b.x * sx;
    let y = b.y * sy;
    let w = b.w * sx;
    let h = b.h * sy;
    let wf = w.max(1) as f32;
    let hf = h.max(1) as f32;
    let aspect = wf / hf;
    if !(0.55..=2.00).contains(&aspect) {
        return false;
    }
    let full_width_band = x <= 8 && x + w >= full_w - 8;
    let bottom_flat_band = y + h >= full_h - 6 && wf > 2.2 * hf;
    if bottom_flat_band {
        return false;
    }
    if full_width_band {
        if area_ratio < 0.62 {
            return false;
        }
        let full_screen = y <= 8 && y + h >= full_h - 8;
        if full_screen && (area_ratio < 0.88 || fill < 0.90) {
            return false;
        }
    }
    true
}

/// 基于实车 4 次成功投桶（41 帧远/中/近/手持）标定的连通域纯红二次校验：
/// - 任意距离真桶均值恒满足：`S ≥ 145`、`R-G ≥ 65`、`R-B ≥ 75`、`G/R ≤ 0.50`、`B/R ≤ 0.46`；
/// - 彻底剔除低饱和肤色/粉红反光/浅红杂物（`S=96..135`, `G=77..153`, `R-B≤70`）；
/// - 近距大面积（`area ≥ 0.58`）再过一道 [`near_red`]：室内纯色正红，或阳光下依然饱和的正红。
fn bucket_color_valid(
    mean_rgb: (u8, u8, u8),
    mean_hsv: (i32, i32, i32),
    area_ratio: f32,
    color: config::BucketColor,
) -> bool {
    match color {
        config::BucketColor::Red => {
            let (r, g, b) = (mean_rgb.0 as i32, mean_rgb.1 as i32, mean_rgb.2 as i32);
            let mean_s = mean_hsv.1;
            if mean_s < 145 || (r - g) < 65 || (r - b) < 75 {
                return false;
            }
            if g * 100 > r * 50 || b * 100 > r * 46 {
                return false;
            }
            if area_ratio >= 0.58 && !near_red(r, g, b, mean_s) {
                return false;
            }
            true
        }
        config::BucketColor::Blue | config::BucketColor::Green => true,
    }
}

/// 近距大面积（`area ≥ 0.58`）的收紧门限，两条过一条即可：
/// - 室内贴桶的纯色正红：`R-G ≥ 170`、`G ≤ 65`、`B ≤ 55`（实测 3/3 满屏真投桶 `R-G=178..225`）；
/// - 第16次修改：阳光下的正红。12-20 瓷砖+阳光下 47 个近距（面积比 0.40~0.58）真桶样本 G 37..90、
///   B 46..100，G、B 被日光抬高，过不了上一条 —— 而投桶线是 0.65，车一靠近到 0.58 就"丢"，停下又看见。
///   它仍满足：饱和度 S ≥ 150（实测最低 160）、`R-G ≥ 120`、`R-B ≥ 100`，且 **B ≥ G**（偏品红一侧的正红）。
///   Run 1 的 7 个围挡误投样本全是 B < G（偏橙一侧）：这一条一个都不放行（它们本来也过不了外形门限）。
fn near_red(r: i32, g: i32, b: i32, s: i32) -> bool {
    let pure = (r - g) >= 170 && g <= 65 && b <= 55;
    let sunlit = (r - g) >= 120 && (r - b) >= 100 && s >= 150 && b >= g;
    pure || sunlit
}

/// 统计命中连通域内像素的精确 `(R,G,B)` 均值与圆周 `(H,S,V)` 均值（直接由 `yuv_to_rgb`
/// 聚合，消除二次 HSV→RGB 舍入偏移及红色跨 0/360 接缝线性平均失真）。
fn sample_box_color(
    frame: &[u8],
    width: usize,
    layout: &ChromaLayout,
    mask: &[u8],
    b: &BucketBox,
) -> ((u8, u8, u8), (i32, i32, i32)) {
    let cw = layout.cw as usize;
    let x0 = b.x.max(0) as usize;
    let y0 = b.y.max(0) as usize;
    let x1 = (b.x + b.w).min(layout.cw).max(0) as usize;
    let y1 = (b.y + b.h).min(layout.ch).max(0) as usize;
    let (mut sr, mut sg, mut sb, mut ss, mut sv, mut n) = (0u64, 0u64, 0u64, 0i64, 0i64, 0u64);
    let (mut sum_cos, mut sum_sin) = (0.0f32, 0.0f32);
    for cy in y0..y1 {
        for cx in x0..x1 {
            if mask[cy * cw + cx] == 0 {
                continue;
            }
            let ((r, g, bl), (h, s, v)) = sample_pixel_color(frame, width, layout, cx, cy);
            sr += r as u64;
            sg += g as u64;
            sb += bl as u64;
            ss += s as i64;
            sv += v as i64;
            if s > 0 {
                let rad = (h as f32).to_radians();
                sum_cos += rad.cos();
                sum_sin += rad.sin();
            }
            n += 1;
        }
    }
    if n == 0 {
        return ((0, 0, 0), (0, 0, 0));
    }
    let mean_h = if sum_cos.hypot(sum_sin) > 1e-4 {
        (sum_sin.atan2(sum_cos).to_degrees().rem_euclid(360.0)).round() as i32 % 360
    } else {
        0
    };
    (
        (
            (sr / n).min(255) as u8,
            (sg / n).min(255) as u8,
            (sb / n).min(255) as u8,
        ),
        (mean_h, (ss / n as i64) as i32, (sv / n as i64) as i32),
    )
}

/// 取单个色度采样点的直接 `(R,G,B)` 与 `(H,S,V)`，保证检测掩膜与连通域均值色彩同源。
fn sample_pixel_color(
    frame: &[u8],
    width: usize,
    layout: &ChromaLayout,
    cx: usize,
    cy: usize,
) -> ((u8, u8, u8), (i32, i32, i32)) {
    let idx = cy * layout.cw as usize + cx;
    let u = frame[layout.u_off + idx];
    let v = frame[layout.v_off + idx];

    let (mut sum, mut n) = (0u32, 0u32);
    for dy in 0..layout.sy as usize {
        let row = cy * layout.sy as usize + dy;
        for dx in 0..layout.sx as usize {
            sum += frame[row * width + cx * layout.sx as usize + dx] as u32;
            n += 1;
        }
    }
    let rgb = yuv_to_rgb((sum / n) as u8, u, v);
    let hsv = rgb2hsv(rgb.0, rgb.1, rgb.2);
    (rgb, hsv)
}

/// 追桶阶段抽样写黑匣子日志的节流计数（每 8 帧记 1 行）。
static BUCKET_BLACKBOX_TICK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn bucket_should_blackbox_log() -> bool {
    let n = BUCKET_BLACKBOX_TICK.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    n % 8 == 0
}

/// 诊断用：把画面里"有颜色"（够饱和、够亮）的采样点的 H/S/V 均值报出来。
///
/// 用来对着真桶标定颜色：`detect_bucket` 判不出来时，这里能告诉你桶的实际色相
/// 落在哪 —— 比如"均值 H=25"就说明该把 `bucket_color` 换成 `red`，"均值 H=215"
/// 却报 not found 说明 `blue` 的窗口漏了它。**它故意不走早退那道判据**：那道是给
/// "当前目标色"用的，而标定恰恰要知道"当前目标色之外还有什么颜色"。
///
/// 用法是把桶怼近相机再跑 `capture --bucket`：均值会被画面里所有饱和色一起拉动，
/// 桶占满画面时才等于桶的颜色。它只用来读数定阈值，不参与控制。
///
/// 注意均值是跨 0/360 卷绕取的：蓝色（240）离接缝远，量蓝色很准；
/// 红色（0/360 正好是接缝）会被拉偏，只能当粗参考。
pub fn bucket_color_stats(
    frame: &[u8],
    width: i32,
    height: i32,
    planar: PlanarFormat,
) -> Option<(i32, i32, i32, usize)> {
    if width <= 0 || height <= 0 {
        return None;
    }
    let layout = ChromaLayout::for_format(planar, width, height);
    if frame.len() < layout.v_off + layout.sample_count() {
        return None;
    }
    let w = width as usize;
    // 和检测器用同一条 S/V 下限(取自目标色预设),只是**不卡色相** —— 这正是标定要看的
    // 东西:被阈值卡掉的那些像素到底是什么色相。
    let preset = target_color();
    let (mut hs, mut ss, mut vs, mut n) = (0i64, 0i64, 0i64, 0usize);
    for cy in 0..layout.ch as usize {
        for cx in 0..layout.cw as usize {
            let (h, s, v) = sample_hsv(frame, w, &layout, cx, cy);
            if s < preset.min_sat || v < preset.min_val {
                continue;
            }
            hs += h as i64;
            ss += s as i64;
            vs += v as i64;
            n += 1;
        }
    }
    if n == 0 {
        return None;
    }
    Some((
        (hs / n as i64) as i32,
        (ss / n as i64) as i32,
        (vs / n as i64) as i32,
        n,
    ))
}

/// 取一个色度采样点，重建出它的 (H, S, V)。
/// 亮度取该采样点覆盖的亮度块均值（I420: 2×2，I422: 2×1）—— 检测器和标定都走这里，
/// 保证"哪里算目标色"和"看到的色相是多少"用的是同一套几何。
fn sample_hsv(
    frame: &[u8],
    width: usize,
    layout: &ChromaLayout,
    cx: usize,
    cy: usize,
) -> (i32, i32, i32) {
    sample_pixel_color(frame, width, layout, cx, cy).1
}

/// 逐采样点判目标色，生成 0/1 掩膜。
fn build_color_mask(frame: &[u8], width: i32, layout: &ChromaLayout) -> Vec<u8> {
    let w = width as usize;
    // 早退判据和颜色判据必须来自同一份预设:各读一次配置既慢,也可能在运行期 init
    // 之后两份对不上,变成"早退按蓝、判据按红"。
    let preset = target_color();
    let mut mask = vec![0u8; layout.sample_count()];
    for cy in 0..layout.ch as usize {
        for cx in 0..layout.cw as usize {
            let idx = cy * layout.cw as usize + cx;
            if preset
                .guard
                .excludes(frame[layout.u_off + idx], frame[layout.v_off + idx])
            {
                continue;
            }
            let (h, s, v) = sample_hsv(frame, w, layout, cx, cy);
            if preset.matches(h, s, v) {
                mask[idx] = 1;
            }
        }
    }
    mask
}

/// BT.601 定点 YUV→RGB，系数与 `image_bridge.rs:317-355` 保持一致
/// （同一条色彩链路，不然两处对"红"的判断会被不同的矩阵悄悄错开）。
fn yuv_to_rgb(y: u8, u: u8, v: u8) -> (u8, u8, u8) {
    let y = y as i32;
    let u = u as i32 - 128;
    let v = v as i32 - 128;
    let r = y + ((91881 * v) >> 16);
    let g = y - ((22554 * u + 46802 * v) >> 16);
    let b = y + ((116130 * u) >> 16);
    (clamp_u8(r), clamp_u8(g), clamp_u8(b))
}

fn clamp_u8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

/// RGB → HSV，**逐字照搬参考**（`test_cmds.cpp:470-488`），包括两个怪癖：
/// 红区的取模 `(G-B) % (delta*6)`，以及负色相 `+360` 回绕后**先转 int 再返回**。
/// 它不是教科书写法，但阈值是针对它的输出调出来的 —— 改了它，`color_preset` 里的窗口就挪了。
fn rgb2hsv(r: u8, g: u8, b: u8) -> (i32, i32, i32) {
    let (r, g, b) = (r as i32, g as i32, b as i32);
    let cmax = r.max(g).max(b);
    let cmin = r.min(g).min(b);
    let delta = cmax - cmin;

    let v = cmax;
    let s = if cmax == 0 { 0 } else { delta * 255 / cmax };
    if delta == 0 {
        return (0, s, v);
    }

    let h = if cmax == r {
        60.0 * ((g - b) % (delta * 6)) as f32 / delta as f32
    } else if cmax == g {
        60.0 * ((b - r) as f32 / delta as f32 + 2.0)
    } else {
        60.0 * ((r - g) as f32 / delta as f32 + 4.0)
    };
    let h = if h < 0.0 { h + 360.0 } else { h };
    (h as i32, s, v)
}

// ── 目标色预设 ──────────────────────────────────────────────────────────
//
// 色相/饱和度这些数值**只出现在这张表里**:配置文件只写颜色名
// (`[bucket] bucket_color = "blue"`),`config::BucketColor` 到这里查判据。
//
// 本仓 `rgb2hsv` 约定:红=0/360、黄=60、绿=120、青=180、纯蓝=240、品红=300。
// 三种颜色的 S/V 下限都沿用参考的 S≥80、V≥50。

/// 一种目标色的完整判据。
#[derive(Clone, Copy, Debug)]
pub struct ColorPreset {
    /// 颜色名,与 TOML 取值一致(日志用)。
    pub name: &'static str,
    /// 窗口一端:不跨接缝时是下界;跨接缝(`wrap`)时是贴着 360 那一段的起点。
    pub hue_min: i32,
    /// 窗口另一端:不跨接缝时是上界;跨接缝时是贴着 0 那一段的终点。
    pub hue_max: i32,
    /// 窗口是否横跨 0/360 接缝(红)。
    pub wrap: bool,
    /// 饱和度下限(0~255)。
    pub min_sat: i32,
    /// 亮度下限(0~255)。
    pub min_val: i32,
    /// 无损早退:哪个色度平面低到阈值以下就一定不是这个颜色。
    guard: ChromaGuard,
}

impl ColorPreset {
    /// `(h, s, v)` 是否落在目标色窗口内。
    fn matches(&self, h: i32, s: i32, v: i32) -> bool {
        if s < self.min_sat || v < self.min_val {
            return false;
        }
        if self.wrap {
            h >= self.hue_min || h <= self.hue_max
        } else {
            (self.hue_min..=self.hue_max).contains(&h)
        }
    }

    /// 色相窗口的可读形式(日志用):跨接缝时写成两段。
    pub fn hue_window_label(&self) -> String {
        if self.wrap {
            format!("H≥{} 或 H≤{}", self.hue_min, self.hue_max)
        } else {
            format!("H∈[{},{}]", self.hue_min, self.hue_max)
        }
    }
}

/// 单平面色度早退判据:那个平面的值低于阈值就一定不是目标色。
///
/// 它是**无损**的(写错只会丢早退、变慢,不会漏检),所以按色相的主通道挑一项就够:
/// 蓝色时 `cmax == B`,而 `Cb - 128 = 0.5B - 0.169R - 0.331G ≥ 0` 恒成立(最坏情况
/// R=G=B 是灰、S=0,本来就过不了判据),所以 Cb 明显低于 128 的像素(绿/红/黄背景)
/// 一定不是蓝;120 是给定点换算留的舍入余量。红看 Cr(V 平面),对称。
/// 绿/青的 U、V 会同时越过 128(H 越靠青 U 越高),没有单平面判据,只能走全路径。
#[derive(Clone, Copy, Debug)]
enum ChromaGuard {
    /// U(Cb) 低于此值 → 不是目标色。
    LowU(u8),
    /// V(Cr) 低于此值 → 不是目标色。
    LowV(u8),
    /// 没有单平面判据。
    None,
}

impl ChromaGuard {
    fn excludes(self, u: u8, v: u8) -> bool {
        match self {
            ChromaGuard::LowU(limit) => u < limit,
            ChromaGuard::LowV(limit) => v < limit,
            ChromaGuard::None => false,
        }
    }
}

/// 颜色名 → 判据。加一种颜色只加一个分支、一行测试。
fn color_preset(color: config::BucketColor) -> ColorPreset {
    match color {
        // 蓝窗**别按"240 两边各放 20"来取**。这个约定下 R=0 时 `H = 60×(4 - G/B)`,
        // 只要蓝里带一点绿,色相就往下漂 —— 真实的蓝桶(深蓝 R=0/G=90/B=170)落在 208,
        // 浅蓝 (100,160,220) 落在 210,紫蓝 (80,60,200) 才到 248;取 [220,260] 会把最
        // 常见的几种蓝全漏掉。所以用 OpenCV 惯例的蓝色区间:0-180 制的 H∈[100,130],
        // 换算到本约定就是 [200,260] —— 盖住上述所有蓝,同时把青(180)挡在外面。
        config::BucketColor::Blue => ColorPreset {
            name: "blue",
            hue_min: 200,
            hue_max: 260,
            wrap: false,
            min_sat: 80,
            min_val: 50,
            guard: ChromaGuard::LowU(120),
        },
        // 基于实车 4 次成功投桶（41 帧远/中/近/手持）实测正红塑料桶标定：
        // 像素级收紧至 H∈[342,360]∪[0,16], S≥120, V≥60（LowV(130) 无损早退），
        // 配合 detect_bucket 内的连通域纯红均值校验（S≥155, R-G≥65, R-B≥75, G/R≤0.50, B/R≤0.42），
        // 稳定覆盖远/中/贴脸真实正红桶，同时从源头滤除粉红反光/肤色/低饱和围挡杂讯。
        config::BucketColor::Red => ColorPreset {
            name: "red",
            hue_min: 342,
            hue_max: 16,
            wrap: true,
            min_sat: 120,
            min_val: 60,
            guard: ChromaGuard::LowV(130),
        },
        // 绿窗居中于 120:上界 160 把青(180)挡在外面,下界 80 与网球的黄绿(55~70)
        // 留出间隔 —— 手里夹着的那颗球不会被当成桶。
        config::BucketColor::Green => ColorPreset {
            name: "green",
            hue_min: 80,
            hue_max: 160,
            wrap: false,
            min_sat: 80,
            min_val: 50,
            guard: ChromaGuard::None,
        },
    }
}

/// 当前配置的目标色判据。`capture --bucket` 用它打印"按什么判"。
pub fn target_color() -> ColorPreset {
    color_preset(config::get().bucket.bucket_color)
}

/// 两遍扫描 + 并查集的 4-连通域标记，照搬参考 `test_cmds.cpp:497-576`。
/// 输入是色度网格上的 0/1 掩膜，返回面积 ≥ `min_area`（采样数）的连通域。
fn find_boxes(mask: &[u8], cw: i32, ch: i32, min_area: i32) -> Vec<BucketBox> {
    let (cw, ch) = (cw as usize, ch as usize);
    let n = cw * ch;
    if mask.len() < n || n == 0 {
        return Vec::new();
    }

    let mut label = vec![0i32; n];
    // parent[0] = 0 占位：标签 0 表示背景。
    let mut parent: Vec<i32> = vec![0];
    let mut next_label = 1i32;

    // 第一遍：只看上、左两个邻居（4-连通）。
    for y in 0..ch {
        for x in 0..cw {
            let idx = y * cw + x;
            if mask[idx] == 0 {
                continue;
            }
            let up = if y > 0 { label[(y - 1) * cw + x] } else { 0 };
            let left = if x > 0 { label[y * cw + x - 1] } else { 0 };
            match (up, left) {
                (0, 0) => {
                    label[idx] = next_label;
                    parent.push(next_label);
                    next_label += 1;
                }
                (u, 0) => label[idx] = u,
                (0, l) => label[idx] = l,
                (u, l) => {
                    label[idx] = l;
                    let (ra, rb) = (
                        uf_find(&mut parent, u as usize),
                        uf_find(&mut parent, l as usize),
                    );
                    if ra != rb {
                        parent[ra] = rb as i32;
                    }
                }
            }
        }
    }

    // 第二遍：路径压缩后统计每个根的包围盒与面积。
    let mut x0 = vec![cw as i32; next_label as usize];
    let mut y0 = vec![ch as i32; next_label as usize];
    let mut x1 = vec![-1i32; next_label as usize];
    let mut y1 = vec![-1i32; next_label as usize];
    let mut cnt = vec![0i32; next_label as usize];
    for y in 0..ch {
        for x in 0..cw {
            let idx = y * cw + x;
            if label[idx] == 0 {
                continue;
            }
            let root = uf_find(&mut parent, label[idx] as usize);
            label[idx] = root as i32;
            cnt[root] += 1;
            let (xi, yi) = (x as i32, y as i32);
            if xi < x0[root] {
                x0[root] = xi;
            }
            if yi < y0[root] {
                y0[root] = yi;
            }
            if xi > x1[root] {
                x1[root] = xi;
            }
            if yi > y1[root] {
                y1[root] = yi;
            }
        }
    }

    let mut boxes = Vec::new();
    for l in 1..next_label as usize {
        // 第二遍之后所有 label 都已指向根，非根节点没有自己的像素。
        if uf_find(&mut parent, l) != l || cnt[l] < min_area {
            continue;
        }
        boxes.push(BucketBox {
            x: x0[l],
            y: y0[l],
            w: x1[l] - x0[l] + 1,
            h: y1[l] - y0[l] + 1,
            area: cnt[l],
        });
    }
    boxes
}

/// 并查集 find，路径减半（避免递归，同参考的 while 写法）。
fn uf_find(parent: &mut [i32], mut x: usize) -> usize {
    while parent[x] as usize != x {
        parent[x] = parent[parent[x] as usize];
        x = parent[x] as usize;
    }
    x
}

// ── 趋近控制 ──────────────────────────────────────────────────────────────

/// 趋近桶时的两轮速度。照搬参考 `tennis.cpp:424-434`：比例转向 + 中心死区 +
/// 两级速度。`cx` 与 `half_w` 都在全分辨率坐标系里。`polarity` 来自
/// `[chassis] turn_reverse`：轮子通道与物理左右反接的底盘用它把差速镜像，
/// 使修正朝物理上正确的一侧；死区/幅值/速度档与极性无关。
fn bucket_approach_command(area_ratio: f32, cx: i32, half_w: i32, polarity: i32) -> (i32, i32) {
    let cfg = config::get().bucket;
    let (approach_spd, brake_spd) = approach_speeds(&cfg);
    let half_w = half_w.max(1);
    let off = cx - half_w;
    let bias = if off.abs() <= cfg.center_dead_zone {
        0
    } else {
        (cfg.k_turn * off as f32 / half_w as f32) as i32
    };
    // 第14次修改:贴近阶段桶框出画、桶心读数不可靠,差速只留微调,直线贴上去(见 `BUCKET_LOCK_*`)。
    let max_bias = if area_ratio >= BUCKET_LOCK_AREA {
        cfg.max_bias.min(BUCKET_LOCK_BIAS)
    } else {
        cfg.max_bias
    };
    let bias = bias.clamp(-max_bias, max_bias) * polarity;
    let spd = if area_ratio >= cfg.area_brake {
        brake_spd
    } else {
        approach_spd
    };
    ((spd + bias).clamp(-100, 100), (spd - bias).clamp(-100, 100))
}

// ── 状态机 ────────────────────────────────────────────────────────────────

/// 找桶原地旋转两轮目标速度：`search_direction` 叠加 `[chassis] turn_reverse` 极性镜像。
#[cfg(test)]
fn search_wheels(cfg: &config::BucketConfig, polarity: i32) -> (i32, i32) {
    search_wheels_with_dir(cfg, cfg.search_direction, polarity)
}

fn search_wheels_with_dir(
    cfg: &config::BucketConfig,
    search_dir: config::BucketSearchDirection,
    polarity: i32,
) -> (i32, i32) {
    let dir = search_dir.motor_sign() * polarity;
    (dir * cfg.search_speed, -dir * cfg.search_speed)
}

/// 逐帧轮速斜坡限速（每帧单轮最多变化 `max_step` cmd），把起转/停转/大转向切换
/// 变成连续平滑过渡，消除底盘左右急冲与反向顿挫。
fn slew_drive(prev: (i32, i32), target: (i32, i32), max_step: i32) -> (i32, i32) {
    let step = max_step.max(1);
    let next_l = prev.0 + (target.0 - prev.0).clamp(-step, step);
    let next_r = prev.1 + (target.1 - prev.1).clamp(-step, step);
    (next_l, next_r)
}

/// 扫桶阶段判定是否仅为画面左右边沿刚露头的小碎片（如 Run 3 实测 5 次 `x=0, area=0.03..0.06`
/// 刚露头就急刹锁死随即 `lost>10`）：跳过边缘小碎片让车身继续顺滑转过半拍，待桶完整入画再稳锁。
fn is_edge_sliver(r: &BucketResult, full_w: i32) -> bool {
    let touches_lr = r.x <= 8 || r.x + r.w >= full_w - 8;
    touches_lr && r.area_ratio < 0.14
}

/// 放球后的倒退阶段。`then_home = true` 时退开后再收臂，否则退完即结束。
fn deposit_backoff_phase(ms: u64, now: Instant, then_home: bool) -> Option<BucketPhase> {
    (ms > 0).then(|| BucketPhase::Backoff {
        until: now + Duration::from_millis(ms),
        then_home,
    })
}

/// 一帧的只读视图，打包成**一个**参数。
///
/// 拆成四个散参数（pixels / width / height / planar）时，任何一处传错都不会报错 ——
/// 只会拿错的几何去算，静默出一堆垃圾。打包之后类型系统替我们盯着这件事。
#[derive(Clone, Copy, Debug)]
pub struct FrameView<'a> {
    pub pixels: &'a [u8],
    pub width: i32,
    pub height: i32,
    pub planar: PlanarFormat,
}

/// 桶流程是否还在进行中。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BucketOutcome {
    Busy,
    /// 放球完成，调用方负责复位球侧状态并回到追球。
    Finished,
}

/// 桶流程的阶段。与 `robot.rs` 的 `GrabPhase` 同构：进入某段时发一次动作，
/// 之后按时间戳推进，主循环照常取帧打日志。
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BucketPhase {
    /// 未启用（默认）。
    Idle,
    /// 旋转搜索目标色桶；看到后连续确认若干帧。
    Find,
    /// 已确认，差速对准并趋近。
    Approaching,
    /// 够近，硬刹 350ms（参考在停车前整段 brake）。
    Braking { until: Instant },
    /// 已松爪，等舵机走完让球落入桶中。
    DepositRelease { until: Instant },
    /// 机械臂归位中，之后按 `then_backoff` 决定是否再倒车或直接结束。
    DepositHome { until: Instant, then_backoff: bool },
    /// 倒退一小段把车头从桶边挪开；`then_home = true` 表示退开后再收臂（防干涉），
    /// `false` 表示退完即结束放球流程。
    Backoff { until: Instant, then_home: bool },
}

/// 趋近前原地对正的状态(`BUCKET_ALIGN_*`;第14次修改起是"小步 + 学增益 + 停稳再测"的闭环)。
#[derive(Clone, Copy, Debug, Default)]
struct AlignState {
    /// 已对正(或超时/次数用尽放弃),之后不再停。
    done: bool,
    /// 第一次停下来对正的时刻:总时长上限的基准。
    since: Option<Instant>,
    /// 原地转脉冲之后的最短静置截止时刻。
    until: Option<Instant>,
    /// 上一帧的偏差与连续稳定帧数:静置到期后,偏差不再变了才量。
    prev_off: Option<i32>,
    stable: u8,
    /// 已发脉冲数、学到的增益(px/ms)、卡死加成(cmd)、上一发脉冲起点的偏差与时长。
    pivots: u8,
    gain: f32,
    boost: i32,
    last: Option<(i32, u64)>,
}

/// 远桶"走一拍、停一拍"逼近的状态(见 `BUCKET_FAR_*`)。
#[derive(Clone, Copy, Debug, Default)]
struct FarApproach {
    /// 有值 = 正在盲走一拍,值是这一拍的截止时刻。
    drive_until: Option<Instant>,
    /// 停住看画的起始时刻与已看帧数。
    look_since: Option<Instant>,
    look_frames: u8,
}

impl FarApproach {
    fn driving(&self, now: Instant) -> bool {
        self.drive_until.is_some_and(|until| now < until)
    }
}

/// 桶流程的全部状态。必须保持 `Copy` —— `RobotState` 依赖它。
#[derive(Clone, Copy, Debug)]
pub struct BucketTrack {
    phase: BucketPhase,
    /// 连续看到桶的帧数（防抖）。
    confirm: i32,
    /// 连续看不到桶的帧数（趋近中用它决定退回搜索）。
    lost: i32,
    /// 趋近中连续达到 `area_deposit` 的帧数（配 `deposit_confirm_frames` 防单帧误投）。
    deposit_confirm: i32,
    /// 第16次修改:本趟逼近中贴到桶前见过的最大面积比(从 `BUCKET_CLOSE_AREA` 起);有值之后丢了不停车重找。
    close_area: Option<f32>,
    /// 第16次修改:近距盲走的起始时刻(近距丢失的第一帧记,再看到桶就清)。
    close_blind_since: Option<Instant>,
    /// 趋近阶段桶中心 `cx` 的平滑 EMA，抑制单帧红桶框抖动引发的左右发飘。
    cx_ema: Option<f32>,
    /// 上一帧下发到左右轮的驱动指令，用于平滑趋近斜坡。
    prev_drive: (i32, i32),
    /// 找桶的定点扫描("转一拍、停一拍");方向记忆在 `robot.rs` 的 `ScanSearch`,这里只管扫。
    scan: crate::robot::ScanSearch,
    /// 上层按方向记忆预计还有几拍转到桶的方位(仅日志用)。
    expect_steps: u16,
    /// 趋近前原地对正的状态。
    align: AlignState,
    /// 远桶"走一拍、停一拍"逼近的状态。
    far: FarApproach,
    /// 可选上层规划器指定的搜索方向覆盖（None 时沿用配置文件 `search_direction`）。
    search_dir_override: Option<config::BucketSearchDirection>,
    /// 可选上层规划器选定的目标桶 ID（0 或 1，供 1~2 桶日志/锚点追踪）。
    target_bucket_id: Option<usize>,
}

impl Default for BucketTrack {
    fn default() -> Self {
        Self {
            phase: BucketPhase::Idle,
            confirm: 0,
            lost: 0,
            deposit_confirm: 0,
            close_area: None,
            close_blind_since: None,
            cx_ema: None,
            prev_drive: (0, 0),
            scan: crate::robot::ScanSearch::default(),
            expect_steps: 0,
            align: AlignState::default(),
            far: FarApproach::default(),
            search_dir_override: None,
            target_bucket_id: None,
        }
    }
}

impl BucketTrack {
    /// 抓到球之后进入：开始找桶。调用方此时夹爪闭合、球在手上。
    pub fn start(&mut self) {
        self.start_with_hint(None, None, 0);
    }

    /// `expect_steps` 是上层按方向记忆给的"预计几拍转到桶的方位"，只进日志。
    pub fn start_with_hint(
        &mut self,
        bucket_id: Option<usize>,
        dir: Option<config::BucketSearchDirection>,
        expect_steps: u16,
    ) {
        self.phase = BucketPhase::Find;
        self.confirm = 0;
        self.lost = 0;
        self.deposit_confirm = 0;
        self.close_area = None;
        self.close_blind_since = None;
        self.cx_ema = None;
        self.prev_drive = (0, 0);
        self.expect_steps = expect_steps;
        self.align = AlignState::default();
        self.far = FarApproach::default();
        // 先看清眼前再起转:抓完球车本来是停着的,停稳"至少两帧"这一条就够了,不再额外等。
        self.scan.stop();
        self.scan.look_first(0);
        self.search_dir_override = dir;
        self.target_bucket_id = bucket_id;
        let eff_dir = dir.unwrap_or(config::get().bucket.search_direction);
        crate::robot::blackbox_log(&format!(
            "[bucket] start color={:?} dir={:?} bkt={:?} expect={} backoff_first={}",
            config::get().bucket.bucket_color,
            eff_dir,
            bucket_id,
            expect_steps,
            config::get().bucket.backoff_before_home,
        ));
    }

    /// 抓到球抬臂完成后立刻进入扫桶:先停住看一帧,下一帧还没看到才起转。
    pub fn start_and_search(&mut self, motor: &mut Motor) {
        self.start_and_search_with_hint(motor, None, None, 0, 0);
    }

    /// `jump_ms`:"回到来时的桶"(第 15 次修改),按方向记忆桶在车头哪一侧、还差多少度,先朝 `dir`
    /// 不停看连续转这么久(上层已给逐拍扫留了余量),再停下逐拍扫。0 = 普通扫描。
    pub fn start_and_search_with_hint(
        &mut self,
        motor: &mut Motor,
        bucket_id: Option<usize>,
        dir: Option<config::BucketSearchDirection>,
        expect_steps: u16,
        jump_ms: u64,
    ) {
        self.start_with_hint(bucket_id, dir, expect_steps);
        motor.hard_stop();
        self.return_jump(motor, jump_ms);
    }

    /// 这里只管按墙钟转完、刹住、停稳看清眼前;折合的拍数计入本轮(满一圈才挪车)。
    fn return_jump(&mut self, motor: &mut Motor, jump_ms: u64) {
        if jump_ms == 0 {
            return;
        }
        let Some(dir) = self.search_dir_override else {
            return;
        };
        let cfg = config::get();
        let (tl, tr) = search_wheels_with_dir(
            &cfg.bucket,
            config::BucketSearchDirection::Left,
            turn_polarity(),
        );
        let sign = if matches!(dir, config::BucketSearchDirection::Left) {
            1
        } else {
            -1
        };
        let spin_ms = u64::from(cfg.chassis.scan_spin_ms.max(1));
        let steps = ((jump_ms + spin_ms / 2) / spin_ms).min(u64::from(u16::MAX)) as u16;
        let (l, r) = crate::robot::scan_wheels((tl, tr), sign);
        crate::robot::drive_for(motor, l, r, jump_ms);
        motor.hard_stop();
        self.scan.skip_turns(steps);
        self.scan.look_first(cfg.chassis.scan_dwell_ms.max(1));
        crate::robot::blackbox_log(&format!(
            "[bucket] return jump {} {}ms ({} steps)",
            dir.label(),
            jump_ms,
            steps
        ));
    }

    pub fn active_bucket_id(&self) -> Option<usize> {
        self.target_bucket_id
    }

    /// 桶流程是不是正在进行（主循环据此决定走不走拷贝路径）。
    pub fn is_active(&self) -> bool {
        !matches!(self.phase, BucketPhase::Idle)
    }

    #[cfg(test)]
    pub fn phase(&self) -> BucketPhase {
        self.phase
    }

    #[cfg(test)]
    pub fn confirm_count(&self) -> i32 {
        self.confirm
    }

    #[cfg(test)]
    pub fn lost_count(&self) -> i32 {
        self.lost
    }

    #[cfg(test)]
    pub fn close_seen(&self) -> bool {
        self.close_area.is_some()
    }

    #[cfg(test)]
    pub fn last_drive(&self) -> (i32, i32) {
        self.prev_drive
    }

    /// 趋近途中桶心还偏离中线:停住,用原地转脉冲把它对到中线,再继续直线趋近(见 `BUCKET_ALIGN_*`)。
    /// 返回 `true` = 这一帧在对正/静置,只刹车,调用方不要再发趋近指令。
    ///
    /// 第14次修改起是闭环小步:每发之后等读数连续两帧稳定再量;时长按上一发实测的增益反推,
    /// 只转剩余偏差的 85%;转不动就加转速。实测同一档脉冲时转时不转、转起来又一发过冲,
    /// 开环的"偏差 × 固定系数"对不准。
    fn align_offcenter(
        &mut self,
        motor: &mut Motor,
        now: Instant,
        off: i32,
        area: f32,
        chassis: &config::ChassisConfig,
    ) -> bool {
        if self.align.done || area < BUCKET_ALIGN_AREA || area >= BUCKET_ALIGN_MAX_AREA {
            return false;
        }
        if let Some(until) = self.align.until {
            motor.hard_stop();
            // 最短静置期之内只记录不计数:余转还在带着桶心走。
            let stable_now = self
                .align
                .prev_off
                .is_some_and(|p| (p - off).abs() <= BUCKET_ALIGN_STABLE_PX);
            self.align.prev_off = Some(off);
            if now < until {
                self.align.stable = 0;
                return true;
            }
            self.align.stable = if stable_now {
                self.align.stable.saturating_add(1)
            } else {
                0
            };
            let overdue = now >= until + Duration::from_millis(BUCKET_ALIGN_SETTLE_MAX_MS);
            if self.align.stable < 2 && !overdue {
                return true;
            }
            self.align.until = None;
            self.align.stable = 0;
            self.align.prev_off = None;
        }
        if off.abs() <= BUCKET_ALIGN_TOL_PX {
            self.align.done = true;
            crate::robot::blackbox_log(&format!(
                "[bucket] aligned off={off} area={area:.3} pivots={} gain={:.2} -> approach",
                self.align.pivots, self.align.gain
            ));
            return false;
        }
        let since = *self.align.since.get_or_insert(now);
        if self.align.pivots >= BUCKET_ALIGN_MAX_PIVOTS
            || now.duration_since(since) >= Duration::from_millis(BUCKET_ALIGN_TIMEOUT_MS)
        {
            self.align.done = true;
            crate::robot::blackbox_log(&format!(
                "[bucket] align give up off={off} area={area:.3} pivots={} -> approach anyway",
                self.align.pivots
            ));
            return false;
        }
        // 上一发的效果:朝中线走了多少像素。走了 → 用实测增益(和旧值各半,抗单发抖动);
        // 没走/走反了 → 静摩擦没破,转速加一档,增益不动。增益按扣掉死区后"真正在转"的时长算。
        if let Some((off0, ms)) = self.align.last {
            let progress = (off0 - off) * off0.signum();
            let turning_ms = ms.saturating_sub(BUCKET_ALIGN_DEAD_MS);
            if progress >= BUCKET_ALIGN_STALL_PX && turning_ms > 0 {
                let measured = (progress as f32 / turning_ms as f32)
                    .clamp(BUCKET_ALIGN_GAIN_MIN, BUCKET_ALIGN_GAIN_MAX);
                self.align.gain = if self.align.gain > 0.0 {
                    0.5 * (self.align.gain + measured)
                } else {
                    measured
                };
                self.align.boost = self.align.boost.saturating_sub(2);
            } else {
                self.align.boost = (self.align.boost + BUCKET_ALIGN_STALL_STEP)
                    .min(crate::robot::PIVOT_STALL_BOOST_MAX);
            }
        }
        let gain = if self.align.gain > 0.0 {
            self.align.gain
        } else {
            BUCKET_ALIGN_GAIN_PX_PER_MS
        };
        // 时长 = 死区 + 剩余偏差 / 增益;下限高于死区,保证每一发都真的在转。
        let ms = ((BUCKET_ALIGN_DEAD_MS as f32
            + off.unsigned_abs() as f32 * BUCKET_ALIGN_AIM_FRAC / gain) as u64)
            .clamp(BUCKET_ALIGN_MIN_MS, BUCKET_ALIGN_MAX_MS);
        let speed = (chassis.turn_pulse_speed.max(20) + self.align.boost).min(BUCKET_ALIGN_SPEED_MAX);
        // 偏差为正 = 桶在右边 → 右转(左轮正、右轮负),与趋近的比例差速同号。
        let turn = speed * turn_polarity() * off.signum();
        crate::robot::drive_for(motor, turn, -turn, ms);
        motor.hard_stop();
        self.prev_drive = (0, 0);
        self.align.pivots += 1;
        self.align.last = Some((off, ms));
        self.align.until = Some(Instant::now() + Duration::from_millis(BUCKET_ALIGN_SETTLE_MS));
        self.align.stable = 0;
        self.align.prev_off = None;
        crate::robot::blackbox_log(&format!(
            "[bucket] align off={off} area={area:.3} -> pivot {ms}ms @ {speed} (gain={gain:.2} boost={} #{})",
            self.align.boost, self.align.pivots
        ));
        true
    }

    /// 远桶逼近(第14次修改,见 `BUCKET_FAR_*`):这一拍在走就照走完;走完/还没走就刹住看,
    /// 看够两帧且停稳 `BUCKET_FAR_LOOK_MS` 后按刚量到的偏差起下一拍。调用方保证 `area < BUCKET_FAR_AREA`。
    fn far_approach(&mut self, motor: &mut Motor, now: Instant, area: f32, cx: i32, width: i32) {
        if let Some(until) = self.far.drive_until {
            if now < until {
                self.drive_toward(motor, area, cx, width);
                return;
            }
            // 这一拍走完:刹住,开始看。
            self.far.drive_until = None;
            self.far.look_since = Some(now);
            self.far.look_frames = 0;
            self.prev_drive = (0, 0);
        }
        motor.hard_stop();
        let since = *self.far.look_since.get_or_insert(now);
        self.far.look_frames = self.far.look_frames.saturating_add(1);
        let looked = now.duration_since(since) >= Duration::from_millis(BUCKET_FAR_LOOK_MS)
            && self.far.look_frames >= BUCKET_FAR_LOOK_FRAMES;
        if !looked {
            return;
        }
        self.far.drive_until = Some(now + Duration::from_millis(BUCKET_FAR_DRIVE_MS));
        self.far.look_since = None;
        self.far.look_frames = 0;
        crate::robot::blackbox_log(&format!(
            "[bucket] far bucket area={:.3} off={} -> drive {}ms",
            area,
            cx - width / 2,
            BUCKET_FAR_DRIVE_MS
        ));
        self.drive_toward(motor, area, cx, width);
    }

    /// 按比例差速朝桶走一步(趋近指令 + 逐帧斜坡)。
    fn drive_toward(&mut self, motor: &mut Motor, area: f32, cx: i32, width: i32) {
        let (tl, tr) = bucket_approach_command(area, cx, width / 2, turn_polarity());
        let (l, rr) = slew_drive(self.prev_drive, (tl, tr), 18);
        self.prev_drive = (l, rr);
        motor.drive(l, rr);
    }

    /// 远桶逼近的"盲走一拍"是否还在进行(单测用)。
    #[cfg(test)]
    fn far_driving(&self, now: Instant) -> bool {
        self.far.driving(now)
    }

    /// 收尾：清干净状态并把控制权交回追球。
    fn finish(&mut self) -> BucketOutcome {
        self.phase = BucketPhase::Idle;
        self.confirm = 0;
        self.lost = 0;
        self.deposit_confirm = 0;
        self.cx_ema = None;
        self.prev_drive = (0, 0);
        self.far = FarApproach::default();
        self.scan.stop();
        crate::robot::blackbox_log("[bucket] done -> back to chase");
        if bucket_log() {
            eprintln!("[bucket] done -> back to chase");
        }
        BucketOutcome::Finished
    }

    /// 推进一帧。`frame` 是拷贝路径(ioctl 4)拿到的平面 YUV 原始字节 ——
    /// 相机 I/O 留在调用方，这里只吃字节，所以单测能直接喂合成帧。
    pub fn step(
        &mut self,
        frame: FrameView<'_>,
        motor: &mut Motor,
        arm: &mut Arm,
        now: Instant,
    ) -> BucketOutcome {
        self.step_with_config(frame, motor, arm, now, config::get())
    }

    pub(crate) fn step_with_config(
        &mut self,
        frame: FrameView<'_>,
        motor: &mut Motor,
        arm: &mut Arm,
        now: Instant,
        full_cfg: config::Config,
    ) -> BucketOutcome {
        let (width, height, planar) = (frame.width, frame.height, frame.planar);
        let cfg = full_cfg.bucket;
        match self.phase {
            BucketPhase::Idle => BucketOutcome::Finished,

            BucketPhase::Braking { until } => {
                if now < until {
                    motor.brake();
                    return BucketOutcome::Busy;
                }
                // 停稳 → 松爪，球落进桶里。
                motor.hard_stop();
                arm.release();
                crate::robot::blackbox_log(&format!(
                    "[bucket] release -> wait {}ms (backoff_first={})",
                    cfg.deposit_ms, cfg.backoff_before_home
                ));
                self.phase = BucketPhase::DepositRelease {
                    until: now + Duration::from_millis(cfg.deposit_ms),
                };
                if bucket_log() {
                    eprintln!("[bucket] deposit: braking done, released ball");
                }
                BucketOutcome::Busy
            }

            BucketPhase::DepositRelease { until } => {
                motor.standby();
                if now < until {
                    return BucketOutcome::Busy;
                }
                if cfg.backoff_before_home {
                    // 先退离桶壁再收臂，避免机械臂在低位往回收时扫到/勾住桶沿。
                    match deposit_backoff_phase(cfg.deposit_backoff_ms, now, true) {
                        Some(phase) => {
                            if bucket_log() {
                                eprintln!(
                                    "[bucket] deposit: ball released -> backing off {}ms before homing arm",
                                    cfg.deposit_backoff_ms
                                );
                            }
                            self.phase = phase;
                        }
                        None => {
                            arm.grab_pos();
                            if bucket_log() {
                                eprintln!("[bucket] deposit: homing arm ({}ms)", cfg.home_ms);
                            }
                            self.phase = BucketPhase::DepositHome {
                                until: now + Duration::from_millis(cfg.home_ms),
                                then_backoff: false,
                            };
                        }
                    }
                } else {
                    arm.grab_pos();
                    if bucket_log() {
                        eprintln!("[bucket] deposit: homing arm ({}ms)", cfg.home_ms);
                    }
                    self.phase = BucketPhase::DepositHome {
                        until: now + Duration::from_millis(cfg.home_ms),
                        then_backoff: cfg.deposit_backoff_ms > 0,
                    };
                }
                BucketOutcome::Busy
            }

            BucketPhase::DepositHome {
                until,
                then_backoff,
            } => {
                motor.standby();
                if now < until {
                    return BucketOutcome::Busy;
                }
                if !then_backoff {
                    return self.finish();
                }
                // 球已落进桶且机械臂已归位,车头还贴着桶壁:先倒一小段再交还追球。
                match deposit_backoff_phase(cfg.deposit_backoff_ms, now, false) {
                    Some(phase) => self.phase = phase,
                    None => return self.finish(),
                }
                BucketOutcome::Busy
            }

            BucketPhase::Backoff { until, then_home } => {
                // 只求离开桶:整段保持倒车速度,到点刹车。按帧定时,
                // 差一帧的位移无所谓 —— 这里不需要抓球后退脉冲那种“退准”。
                if now < until {
                    motor.backward(full_cfg.chassis.backward_speed);
                    return BucketOutcome::Busy;
                }
                motor.brake();
                if then_home {
                    arm.grab_pos();
                    if bucket_log() {
                        eprintln!(
                            "[bucket] deposit: backed off from bucket -> homing arm ({}ms)",
                            cfg.home_ms
                        );
                    }
                    self.phase = BucketPhase::DepositHome {
                        until: now + Duration::from_millis(cfg.home_ms),
                        then_backoff: false,
                    };
                    return BucketOutcome::Busy;
                }
                if bucket_log() {
                    eprintln!("[bucket] deposit: backed off, handing back to chase");
                }
                self.finish()
            }

            BucketPhase::Find => {
                match detect_bucket(frame.pixels, width, height, planar, cfg.min_area_fullres) {
                    Some(r) if !is_edge_sliver(&r, width) => {
                        self.confirm += 1;
                        self.lost = 0;
                        self.deposit_confirm = 0;
                        self.cx_ema = None;
                        self.prev_drive = (0, 0);
                        self.scan.stop();
                        // 确认期内立刻刹稳（双保险 STOP+BRAKE），别边转边确认或滑行过头。
                        motor.hard_stop();
                        if self.confirm >= cfg.confirm_frames {
                            self.phase = BucketPhase::Approaching;
                            self.confirm = 0;
                            self.align = AlignState::default();
                            self.cx_ema = Some(r.cx as f32);
                            if bucket_log() {
                                eprintln!(
                                    "[bucket] confirmed, area={:.3} -> approach",
                                    r.area_ratio
                                );
                            }
                            crate::robot::blackbox_log(&format!(
                                "[bucket] confirmed area={:.3} cx={} cy={} bbox=({},{},{},{}) fill={:.2} rgb=({},{},{}) hsv=({},{},{}) -> approach",
                                r.area_ratio,
                                r.cx,
                                r.cy,
                                r.x,
                                r.y,
                                r.w,
                                r.h,
                                r.fill_ratio,
                                r.mean_rgb.0,
                                r.mean_rgb.1,
                                r.mean_rgb.2,
                                r.mean_hsv.0,
                                r.mean_hsv.1,
                                r.mean_hsv.2,
                            ));
                        } else if bucket_log() {
                            eprintln!(
                                "[bucket] find: seen {}/{} area={:.3}",
                                self.confirm, cfg.confirm_frames, r.area_ratio
                            );
                        }
                    }
                    seen_opt => {
                        let edge_sliver = seen_opt.is_some();
                        // 刚看到过一眼又漏了:多半是那一拍还没停稳,先再看一拍,别转走。
                        if self.confirm > 0 {
                            self.scan
                                .look_first(full_cfg.chassis.scan_dwell_ms.max(1));
                        }
                        self.confirm = 0;
                        if !edge_sliver {
                            self.lost += 1;
                        }
                        // 方向由上层规划提示或 `[bucket] search_direction` 指定，并经过 `[chassis] turn_reverse` 极性镜像。
                        // 定点扫描("转一拍、停一拍"):连续快转时 1m 外的桶在运动模糊里一次都检不出
                        // (12-19 下午:离桶 1.2m 连转 5 圈、耗时 27.5s),车停住的那两帧才可靠。
                        let eff_dir = self.search_dir_override.unwrap_or(cfg.search_direction);
                        self.scan.dir = if matches!(eff_dir, config::BucketSearchDirection::Left) {
                            1
                        } else {
                            -1
                        };
                        let (tl, tr) = search_wheels_with_dir(
                            &cfg,
                            config::BucketSearchDirection::Left,
                            turn_polarity(),
                        );
                        let back = -full_cfg.chassis.backward_speed.max(20);
                        let move_every =
                            BUCKET_SCAN_TURNS_BEFORE_MOVE * full_cfg.chassis.scan_steps_per_turn.max(2) as u16;
                        self.scan.step(motor, now, &full_cfg, (tl, tr), move_every, |m, n| {
                            crate::robot::blackbox_log(&format!(
                                "[bucket] scan: no bucket after {} turns -> reverse {}ms (#{n})",
                                BUCKET_SCAN_TURNS_BEFORE_MOVE, BUCKET_SCAN_REVERSE_MS
                            ));
                            crate::robot::drive_for(m, back, back, BUCKET_SCAN_REVERSE_MS);
                        });
                        if !edge_sliver && (self.lost == 1 || self.lost % 12 == 0) {
                            crate::robot::blackbox_log(&format!(
                                "[bucket] find scan {} lost={} step={}",
                                eff_dir.label(),
                                self.lost,
                                self.scan.turn_steps()
                            ));
                        }
                        if bucket_log() {
                            eprintln!(
                                "[bucket] find: scanning {}, lost={} sliver={}",
                                eff_dir.label(),
                                self.lost,
                                edge_sliver
                            );
                        }
                    }
                }
                BucketOutcome::Busy
            }

            BucketPhase::Approaching => {
                match detect_bucket(frame.pixels, width, height, planar, cfg.min_area_fullres) {
                    None => {
                        // 远桶"盲走一拍"进行中:这么远行驶中本来就检不出(见 `BUCKET_FAR_*`),照走完
                        // 这一拍;停住之后还看不到才算丢。
                        if self.far.driving(now) {
                            let (l, rr) = self.prev_drive;
                            motor.drive(l, rr);
                            return BucketOutcome::Busy;
                        }
                        self.lost += 1;
                        self.deposit_confirm = 0;
                        self.cx_ema = None;
                        self.align.until = None;
                        self.align.stable = 0;
                        self.align.prev_off = None;
                        // 第16次修改:已经贴到桶前才丢的,不停车重找 —— 桶就在跟前,丢多半是太近出画。
                        // 按制动档直走继续贴;盲走够了还看不到就直接开爪(该投就投)。
                        if self.close_area.is_some() {
                            let since = match self.close_blind_since {
                                Some(t) => t,
                                None => {
                                    self.close_blind_since = Some(now);
                                    crate::robot::blackbox_log(&format!(
                                        "[bucket] lost at close range (area {:.2}) -> keep closing blind {}ms",
                                        self.close_area.unwrap_or(0.0),
                                        BUCKET_CLOSE_BLIND_MS
                                    ));
                                    now
                                }
                            };
                            if now.duration_since(since) < Duration::from_millis(BUCKET_CLOSE_BLIND_MS) {
                                let (l, rr) = bucket_approach_command(
                                    cfg.area_brake.max(BUCKET_CLOSE_AREA),
                                    width / 2,
                                    width / 2,
                                    turn_polarity(),
                                );
                                self.prev_drive = (l, rr);
                                motor.drive(l, rr);
                                if bucket_log() {
                                    eprintln!(
                                        "[bucket] approach: blind {}ms, L={} R={}",
                                        now.duration_since(since).as_millis(),
                                        l,
                                        rr
                                    );
                                }
                            } else {
                                self.phase = BucketPhase::Braking {
                                    until: now + Duration::from_millis(cfg.brake_ms),
                                };
                                self.prev_drive = (0, 0);
                                motor.hard_stop();
                                crate::robot::blackbox_log(&format!(
                                    "[bucket] blind deposit: lost {} frames in {}ms at close range -> brake {}ms",
                                    self.lost,
                                    now.duration_since(since).as_millis(),
                                    cfg.brake_ms
                                ));
                            }
                            return BucketOutcome::Busy;
                        }
                        self.prev_drive = (0, 0);
                        // 丢失期间一律刹稳等桶重现:既不盲冲,也不盲转 —— 转到哪儿由扫描拍决定。
                        motor.hard_stop();
                        if self.lost > cfg.lost_frames {
                            self.phase = BucketPhase::Find;
                            self.confirm = 0;
                            // 先看一眼眼前,再继续定点扫。
                            self.scan
                                .look_first(full_cfg.chassis.scan_dwell_ms.max(1));
                            crate::robot::blackbox_log(&format!(
                                "[bucket] approach lost>{}, resume scan {}",
                                cfg.lost_frames,
                                self.search_dir_override
                                    .unwrap_or(cfg.search_direction)
                                    .label()
                            ));
                        }
                        if bucket_log() {
                            eprintln!("[bucket] approach: lost {}/{}", self.lost, cfg.lost_frames);
                        }
                    }
                    Some(r) => {
                        self.lost = 0;
                        // 贴到桶前了:之后再丢也不回头重找(见 `BUCKET_CLOSE_AREA`);盲走计时清零。
                        self.close_blind_since = None;
                        if r.area_ratio >= BUCKET_CLOSE_AREA {
                            self.close_area = Some(self.close_area.map_or(r.area_ratio, |a| a.max(r.area_ratio)));
                        }
                        let cx_smooth = match self.cx_ema {
                            Some(prev) => {
                                let next = prev + 0.50 * (r.cx as f32 - prev);
                                self.cx_ema = Some(next);
                                next.round() as i32
                            }
                            None => {
                                self.cx_ema = Some(r.cx as f32);
                                r.cx
                            }
                        };
                        // 第14次修改:桶还很远(行驶中检不出)就走一拍停一拍,不进连续趋近。
                        if r.area_ratio < BUCKET_FAR_AREA {
                            self.align.until = None;
                            self.align.stable = 0;
                            self.align.prev_off = None;
                            self.far_approach(motor, now, r.area_ratio, cx_smooth, width);
                            return BucketOutcome::Busy;
                        }
                        self.far = FarApproach::default();
                        // 桶心还偏离中线:先停住原地对正再直线趋近(对正/静置帧只刹车)。
                        if self.align_offcenter(
                            motor,
                            now,
                            cx_smooth - width / 2,
                            r.area_ratio,
                            &full_cfg.chassis,
                        ) {
                            return BucketOutcome::Busy;
                        }
                        if r.area_ratio >= cfg.area_deposit {
                            self.deposit_confirm += 1;
                            self.prev_drive = (0, 0);
                            motor.hard_stop();
                            if self.deposit_confirm >= cfg.deposit_confirm_frames.max(1) {
                                self.phase = BucketPhase::Braking {
                                    until: now + Duration::from_millis(cfg.brake_ms),
                                };
                                self.deposit_confirm = 0;
                                if bucket_log() {
                                    eprintln!(
                                        "[bucket] area={:.3} -> brake {}ms",
                                        r.area_ratio, cfg.brake_ms
                                    );
                                }
                                crate::robot::blackbox_log(&format!(
                                    "[bucket] deposit trigger area={:.3} cx={} cy={} bbox=({},{},{},{}) fill={:.2} rgb=({},{},{}) -> brake {}ms",
                                    r.area_ratio,
                                    r.cx,
                                    r.cy,
                                    r.x,
                                    r.y,
                                    r.w,
                                    r.h,
                                    r.fill_ratio,
                                    r.mean_rgb.0,
                                    r.mean_rgb.1,
                                    r.mean_rgb.2,
                                    cfg.brake_ms,
                                ));
                            }
                        } else {
                            self.deposit_confirm = 0;
                            let (tl, tr) = bucket_approach_command(
                                r.area_ratio,
                                cx_smooth,
                                width / 2,
                                turn_polarity(),
                            );
                            let (l, rr) = slew_drive(self.prev_drive, (tl, tr), 18);
                            self.prev_drive = (l, rr);
                            motor.drive(l, rr);
                            if bucket_should_blackbox_log() {
                                crate::robot::blackbox_log(&format!(
                                    "[bucket] approach area={:.3} cx={} cy={} off={} bbox=({},{},{},{}) fill={:.2} rgb=({},{},{}) hsv=({},{},{}) L={} R={}",
                                    r.area_ratio,
                                    r.cx,
                                    r.cy,
                                    r.cx - width / 2,
                                    r.x,
                                    r.y,
                                    r.w,
                                    r.h,
                                    r.fill_ratio,
                                    r.mean_rgb.0,
                                    r.mean_rgb.1,
                                    r.mean_rgb.2,
                                    r.mean_hsv.0,
                                    r.mean_hsv.1,
                                    r.mean_hsv.2,
                                    l,
                                    rr,
                                ));
                            }
                            if bucket_log() {
                                eprintln!(
                                    "[bucket] approach area={:.3} cx={} off={} L={} R={}",
                                    r.area_ratio,
                                    r.cx,
                                    r.cx - width / 2,
                                    l,
                                    rr
                                );
                            }
                        }
                    }
                }
                BucketOutcome::Busy
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arm::Arm;
    use crate::motor::Motor;

    const W: i32 = 640;
    const H: i32 = 480;

    /// BT.601 正向（测试侧），与 `yuv_to_rgb` 的定点逆变换配对使用。
    fn rgb_to_yuv601(r: u8, g: u8, b: u8) -> (u8, u8, u8) {
        let (r, g, b) = (r as f32, g as f32, b as f32);
        let y = 0.299 * r + 0.587 * g + 0.114 * b;
        let cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b;
        let cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b;
        (
            y.round().clamp(0.0, 255.0) as u8,
            cb.round().clamp(0.0, 255.0) as u8,
            cr.round().clamp(0.0, 255.0) as u8,
        )
    }

    /// 测试用的"桶"颜色：纯蓝（H=240，落在 blue 窗正中）。
    /// 换目标色时改这里和 `color_preset` 的预设表，其余测试跟着走。
    const TEST_BUCKET_RGB: (u8, u8, u8) = (0, 0, 255);

    /// 造一帧平面 YUV：灰底 + 若干纯目标色矩形（全分辨率坐标，必须偶数对齐，
    /// 这样每个色度采样点覆盖的亮度块要么全是目标色要么全灰，边界不含糊）。
    fn synthetic(
        w: usize,
        h: usize,
        planar: PlanarFormat,
        rects: &[(usize, usize, usize, usize)],
    ) -> Vec<u8> {
        let y_size = w * h;
        let c_size = match planar {
            PlanarFormat::I420 => w * h / 4,
            PlanarFormat::I422 => w * h / 2,
        };
        let mut f = vec![128u8; y_size + c_size * 2];
        let (ry, ru, rv) = rgb_to_yuv601(TEST_BUCKET_RGB.0, TEST_BUCKET_RGB.1, TEST_BUCKET_RGB.2);
        for &(x, y, rw, rh) in rects {
            assert!(
                x % 2 == 0 && y % 2 == 0 && rw % 2 == 0 && rh % 2 == 0,
                "测试矩形必须偶数对齐"
            );
            assert!(
                x + rw <= w && y + rh <= h,
                "测试矩形越界:{x},{y},{rw},{rh} 不在 {w}×{h} 内"
            );
            for row in y..y + rh {
                f[row * w + x..row * w + x + rw].fill(ry);
            }
            let cw = w / 2;
            let (v_off, row_scale) = match planar {
                PlanarFormat::I420 => (y_size + c_size, 2usize),
                PlanarFormat::I422 => (y_size + c_size, 1usize),
            };
            for row in y..y + rh {
                if row_scale == 2 && row % 2 != 0 {
                    continue;
                }
                let crow = row / row_scale;
                for col in (x..x + rw).step_by(2) {
                    let idx = crow * cw + col / 2;
                    f[y_size + idx] = ru;
                    f[v_off + idx] = rv;
                }
            }
        }
        f
    }

    // ── 颜色判据 ──────────────────────────────────────────────────────────

    #[test]
    fn converts_rgb_to_hsv_like_the_reference() {
        assert_eq!(rgb2hsv(255, 0, 0), (0, 255, 255), "纯红:H=0");
        assert_eq!(rgb2hsv(0, 255, 0), (120, 255, 255), "纯绿:H=120");
        assert_eq!(rgb2hsv(0, 0, 255), (240, 255, 255), "纯蓝:H=240");
        // 灰色:delta=0,S=0。
        assert_eq!(rgb2hsv(100, 100, 100), (0, 0, 100));
        // G<B 的红(品红一侧):靠取模 + `+360` 回绕落到 300~360。
        let (h, s, v) = rgb2hsv(200, 50, 150);
        assert!((300..360).contains(&h), "期望落在回绕段,实得 H={h}");
        assert!(s > 0 && v == 200);
    }

    /// 蓝窗边界必须是闭的，且不许把色相环上的邻居放进来。
    #[test]
    fn blue_window_boundaries_match() {
        // 窗口 [200, 260]，门槛 S≥80、V≥50。
        let blue = color_preset(config::BucketColor::Blue);
        assert!(blue.matches(blue.hue_min, 80, 50), "闭区间左端");
        assert!(blue.matches(blue.hue_max, 80, 50), "闭区间右端");
        assert!(!blue.matches(blue.hue_min - 1, 255, 255), "左端外一点");
        assert!(!blue.matches(blue.hue_max + 1, 255, 255), "右端外一点");
        assert!(!blue.matches(240, 79, 255), "S 差一点");
        assert!(!blue.matches(240, 255, 49), "V 差一点");
        // 色相环上的非蓝邻居一个都不许漏进来。青(180)是左边界最近的那个。
        for h in [0, 60, 120, 180, 190, 270, 300, 340] {
            assert!(!blue.matches(h, 255, 255), "H={h} 不该被判成桶");
        }
    }

    /// 红窗横跨 0/360 接缝，按实车 4 次成功投桶标定为 [342..360] ∪ [0..16]（S≥120, V≥60），
    /// 兼顾真实正红塑料桶的轻微白平衡偏暖（H=10..16）与塑料反光轻微偏品红（H=342..359），
    /// 同时挡住低饱和肤色/粉灰反光。
    #[test]
    fn red_window_wraps_across_the_hue_seam() {
        let red = color_preset(config::BucketColor::Red);
        assert!(red.wrap);
        for h in [342, 345, 355, 359, 0, 6, 12, 16] {
            assert!(red.matches(h, 255, 255), "红桶标定窗该收下 H={h}");
        }
        for h in [17, 25, 30, 60, 120, 200, 240, 300, 330, 341] {
            assert!(!red.matches(h, 255, 255), "红桶标定窗不该收非红 H={h}");
        }
        assert!(!red.matches(0, 119, 255), "低于 S=120 的低饱和粉灰反光不该收");
        assert!(!red.matches(0, 255, 59), "低于 V=60 的过暗阴影不该收");
        assert!(red.matches(15, 120, 60), "边界值 H=15,S=120,V=60 应通过");
    }

    /// 实测正红塑料桶（Run 1 手持 + Run 2/3 4 次成功投桶 41 帧远/中/近样本）双层判据回归测试：
    /// 100% 放行真实红桶，100% 拦截 Run 1 全部 7 次满屏误投围挡与粉红/肤色/背景杂讯。
    #[test]
    fn red_observation_window_keeps_shifted_red_bucket_and_rejects_non_red() {
        let red = color_preset(config::BucketColor::Red);
        // 真实正红塑料桶样本（覆盖远/中/贴脸/手持，含白平衡微偏品红与微偏暖橙）
        for (label, rgb, area) in [
            ("Run1 手持 60cm", (154, 44, 15), 0.100),
            ("Run1 手持 40cm", (150, 33, 7), 0.110),
            ("Run2 远距微偏冷", (150, 51, 54), 0.156),
            ("Run2 中距反光", (228, 71, 67), 0.307),
            ("Run2 投桶1 满屏", (229, 8, 20), 0.999),
            ("Run2 远距暗角", (141, 69, 57), 0.070),
            ("Run2 投桶2 满屏", (239, 14, 32), 1.000),
            ("Run3 中距偏暖", (229, 58, 50), 0.254),
            ("Run3 投桶3 近距", (239, 61, 49), 0.670),
            ("Run3 投桶4 满屏", (220, 29, 22), 0.998),
            // 第16次修改:12-20 瓷砖+阳光下实测真桶均值(那一轮检出面积比最高 0.57,近距两帧按同批
            // 0.30~0.57 的颜色外推):G、B 被日光抬高,过不了室内纯色门限,但仍是饱和的正红。
            ("12-20 阳光下近距", (230, 75, 88), 0.620),
            ("12-20 阳光下贴桶", (239, 85, 93), 0.950),
            ("12-20 阳光下暗面", (215, 69, 87), 0.700),
        ] {
            let (h, s, v) = rgb2hsv(rgb.0, rgb.1, rgb.2);
            assert!(
                red.matches(h, s, v),
                "真实红桶 {label} {rgb:?} (H={h},S={s},V={v}) 应通过像素红窗"
            );
            assert!(
                bucket_color_valid(rgb, (h, s, v), area, config::BucketColor::Red),
                "真实红桶 {label} {rgb:?} (area={area}) 应通过连通域纯红校验"
            );
        }
        // 实测误检样本（Run 1 满屏泛红围挡 + 粉红/肤色/背景杂讯）必须被连通域纯红校验拒绝
        for (label, rgb, area) in [
            ("Run1 满屏误投1", (171, 59, 50), 0.629),
            ("Run1 满屏误投2", (205, 75, 66), 0.661),
            ("Run1 满屏误投3", (187, 61, 47), 0.742),
            ("Run1 满屏误投4", (241, 77, 76), 0.780),
            ("Run1 满屏误投5", (198, 91, 70), 0.638),
            ("Run1 满屏误投6", (215, 63, 51), 0.787),
            ("围挡在阳光下变亮(B 仍不高于 G)", (250, 95, 92), 0.780),
            ("粉红反光 B>G 但饱和度不够", (235, 110, 118), 0.700),
            ("Run1 粉红背景墙", (176, 94, 101), 0.008),
            ("Run2 肤色/木地板", (169, 108, 92), 0.030),
            ("Run2 粉白高光", (253, 153, 158), 0.030),
            ("Run1 远距杂点", (85, 45, 33), 0.030),
        ] {
            let (h, s, v) = rgb2hsv(rgb.0, rgb.1, rgb.2);
            assert!(
                !bucket_color_valid(rgb, (h, s, v), area, config::BucketColor::Red),
                "实测误检 {label} {rgb:?} (H={h},S={s},V={v}, area={area}) 必须被拒绝"
            );
        }
    }

    /// 满屏 4 边贴边围挡（area=0.63..0.79, fill=0.63..0.79）必须被拒绝，
    /// 真实贴脸满屏红桶（area=0.998..1.000, fill=1.00）必须放行。
    #[test]
    fn full_screen_flood_rejected_while_true_closeup_bucket_passes() {
        let false_wall = BucketBox {
            x: 0,
            y: 0,
            w: 320,
            h: 360,
            area: (320.0 * 360.0 * 0.74) as i32,
        };
        assert!(
            !bucket_shape_valid(&false_wall, 0.74, 640, 360, 2, 1),
            "Run 1 满屏 74% 泛红围挡必须被拒绝"
        );
        let true_closeup = BucketBox {
            x: 0,
            y: 0,
            w: 320,
            h: 360,
            area: 320 * 360,
        };
        assert!(
            bucket_shape_valid(&true_closeup, 1.0, 640, 360, 2, 1),
            "真实贴脸满屏正红桶 (area=1.0, fill=1.0) 必须放行"
        );
    }

    /// `sample_box_color` 圆周色相均值在纯红（H 跨 0/360）时不得漂移到 100~300。
    #[test]
    fn sample_box_color_uses_circular_hue_mean_for_red() {
        let (ry, ru, rv) = rgb_to_yuv601(229, 10, 18);
        let (w, h) = (640usize, 360usize);
        let mut f = vec![128u8; w * h * 2];
        f[..w * h].fill(ry);
        let layout = ChromaLayout::for_format(PlanarFormat::I422, w as i32, h as i32);
        let mask = vec![1u8; layout.sample_count()];
        for cy in 100..260 {
            for cx in 100..220 {
                let idx = cy * layout.cw as usize + cx;
                f[layout.u_off + idx] = ru;
                f[layout.v_off + idx] = rv;
            }
        }
        let b = BucketBox {
            x: 100,
            y: 100,
            w: 120,
            h: 160,
            area: 120 * 160,
        };
        let (rgb, hsv) = sample_box_color(&f, w, &layout, &mask, &b);
        assert!(
            hsv.0 <= 10 || hsv.0 >= 350,
            "纯红圆周色相均值应落在 0 附近，实得 hsv={hsv:?} rgb={rgb:?}"
        );
        assert!(rgb.0 >= 220 && rgb.1 <= 20 && rgb.2 <= 25);
    }

    /// 扫桶阶段跳过左右边沿小碎片（防 Run 3 5 次刚露头就急刹丢锁），大块居中桶正常锁定。
    #[test]
    fn edge_sliver_skips_tiny_border_peek_only() {
        let make = |x, y, w, h, area_ratio| BucketResult {
            area_ratio,
            cx: x + w / 2,
            cy: y + h / 2,
            x,
            y,
            w,
            h,
            fill_ratio: 0.8,
            mean_rgb: (180, 30, 30),
            mean_hsv: (0, 212, 180),
        };
        assert!(is_edge_sliver(&make(0, 134, 180, 93, 0.064), 640));
        assert!(is_edge_sliver(&make(580, 100, 60, 80, 0.04), 640));
        assert!(!is_edge_sliver(&make(300, 80, 220, 180, 0.12), 640));
        assert!(!is_edge_sliver(&make(0, 0, 620, 360, 0.90), 640));
    }

    /// `slew_drive` 逐帧平滑限速，单步不超限且最终精确收敛到目标轮速。
    #[test]
    fn slew_drive_limits_step_and_converges() {
        let mut cur = (0, 0);
        let target = (-48, 48);
        cur = slew_drive(cur, target, 22);
        assert_eq!(cur, (-22, 22));
        cur = slew_drive(cur, target, 22);
        assert_eq!(cur, (-44, 44));
        cur = slew_drive(cur, target, 22);
        assert_eq!(cur, (-48, 48));
    }

    /// 31×28cm 塑料桶强硬几何外形与实心度过滤（640×360 全分辨率口径）：
    /// 放行 40~80cm 及贴脸 25cm 实心桶，一刀切死 Run 1 的全屏横带、沉底扁条、细长反光与散碎图案。
    #[test]
    fn bucket_shape_filter_keeps_31x28_bucket_and_rejects_stripes_or_patterns() {
        // I422: sx=2, sy=1, 640x360
        for (label, b) in [
            (
                "80cm 31x28 桶 (215x194)",
                BucketBox {
                    x: 106,
                    y: 80,
                    w: 107,
                    h: 194,
                    area: (107 * 194 * 3) / 4,
                },
            ),
            (
                "60cm 31x28 桶 (288x220)",
                BucketBox {
                    x: 88,
                    y: 70,
                    w: 144,
                    h: 220,
                    area: (144 * 220 * 3) / 4,
                },
            ),
            (
                "40cm 31x28 桶 (430x320)",
                BucketBox {
                    x: 52,
                    y: 20,
                    w: 215,
                    h: 320,
                    area: (215 * 320 * 7) / 10,
                },
            ),
            (
                "25cm 贴脸放球 (550x360, area>=0.62 允许贴边)",
                BucketBox {
                    x: 0,
                    y: 0,
                    w: 275,
                    h: 360,
                    area: (275 * 360 * 7) / 10,
                },
            ),
        ] {
            let area = b.area as f32 / (320.0 * 360.0);
            assert!(
                bucket_shape_valid(&b, area, 640, 360, 2, 1),
                "{label} 应通过几何过滤 (area={area:.3})"
            );
        }

        // Run 1 实测误检全屏横带 & 沉底扁条必须全部拒绝。
        for (label, b) in [
            (
                "Run 1 全屏横带 (0,195,640,165)",
                BucketBox {
                    x: 0,
                    y: 195,
                    w: 320,
                    h: 165,
                    area: (320 * 165 * 6) / 10,
                },
            ),
            (
                "Run 1 全屏横带 (0,121,640,239)",
                BucketBox {
                    x: 0,
                    y: 121,
                    w: 320,
                    h: 239,
                    area: (320 * 239 * 65) / 100,
                },
            ),
            (
                "Run 1 全屏横带 (0,56,640,304)",
                BucketBox {
                    x: 0,
                    y: 56,
                    w: 320,
                    h: 304,
                    area: (320 * 304 * 48) / 100,
                },
            ),
            (
                "沉底极扁条 (40,246,560,114, w=4.9h>2.2h)",
                BucketBox {
                    x: 20,
                    y: 246,
                    w: 280,
                    h: 114,
                    area: 280 * 114,
                },
            ),
            (
                "细长竖条 (300,20,32,180)",
                BucketBox {
                    x: 150,
                    y: 20,
                    w: 16,
                    h: 180,
                    area: 16 * 180,
                },
            ),
            (
                "低实心度散碎围挡图案 (fill=0.45<0.50)",
                BucketBox {
                    x: 60,
                    y: 80,
                    w: 100,
                    h: 100,
                    area: 4500,
                },
            ),
        ] {
            let area = b.area as f32 / (320.0 * 360.0);
            assert!(
                !bucket_shape_valid(&b, area, 640, 360, 2, 1),
                "{label} 必须拒绝 (area={area:.3})"
            );
        }
    }

    /// 无论选哪个颜色，网球（黄绿 H≈55~70）都不许被判成桶 —— 否则追桶循环会把
    /// 手里夹着的那颗球当成目标。
    #[test]
    fn no_preset_takes_the_tennis_ball_for_a_bucket() {
        for color in [
            config::BucketColor::Blue,
            config::BucketColor::Red,
            config::BucketColor::Green,
        ] {
            let preset = color_preset(color);
            for h in 50..=75 {
                assert!(
                    !preset.matches(h, 255, 255),
                    "{} 把网球 H={h} 当桶了",
                    preset.name
                );
            }
        }
    }

    /// 早退只能让进算更快，不许挡住真正的目标色。
    #[test]
    fn chroma_guard_never_hides_the_target_colour() {
        let blue = color_preset(config::BucketColor::Blue);
        let (_, u, _) = rgb_to_yuv601(0, 90, 170);
        assert!(!blue.guard.excludes(u, 128), "深蓝桶被 U 早退挡掉了");
        let red = color_preset(config::BucketColor::Red);
        let (_, _, v) = rgb_to_yuv601(200, 30, 30);
        assert!(!red.guard.excludes(128, v), "红桶被 V 早退挡掉了");
        // 绿色没有单平面判据，任何色度值都不许早退。
        let green = color_preset(config::BucketColor::Green);
        assert!(!green.guard.excludes(255, 255));
    }

    /// 窗口必须盖住**真实的蓝**，不是只盖住"纯蓝"。这个约定下 R=0 时
    /// `H = 60×(4 - G/B)`，蓝里带绿就往下漂 —— 顺手把这块盯住，
    /// 免得以后有人把窗口"对称地"调回 240±20。
    #[test]
    fn hue_window_covers_realistic_blue_objects() {
        // 几种真实蓝物体在该 RGB 下的色相(见 rgb2hsv 的算法)。
        let realistic_blues = [
            ((0u8, 0u8, 255u8), 240), // 理想纯蓝
            ((0, 90, 170), 208),      // 常见深蓝塑料桶
            ((0, 60, 120), 210),      // 更暗的蓝
            ((30, 80, 200), 222),     // 标准中蓝
            ((100, 160, 220), 210),   // 浅蓝/天蓝
            ((80, 60, 200), 248),     // 偏紫的蓝
            ((20, 35, 90), 227),      // 藏青
        ];
        for ((r, g, b), expect) in realistic_blues {
            let (h, s, v) = rgb2hsv(r, g, b);
            assert_eq!(h, expect, "({r},{g},{b}) 的色相遇算计有变");
            assert!(
                color_preset(config::BucketColor::Blue).matches(h, s, v),
                "({r},{g},{b}) H={h} 应被判成蓝"
            );
        }
    }

    #[test]
    fn converts_yuv_back_to_rgb() {
        let (r, g, b) = yuv_to_rgb(76, 85, 255);
        assert!(
            r > 240 && g < 20 && b < 20,
            "纯红应还原成红,实得 {r},{g},{b}"
        );
        let (r, g, b) = yuv_to_rgb(128, 128, 128);
        assert!(
            (r as i32 - 128).abs() <= 2
                && (g as i32 - 128).abs() <= 2
                && (b as i32 - 128).abs() <= 2,
            "灰应还原成灰,实得 {r},{g},{b}"
        );
    }

    // ── 检测器 ────────────────────────────────────────────────────────────

    #[test]
    fn finds_a_blue_rect_and_reports_full_resolution_coords() {
        let frame = synthetic(640, 480, PlanarFormat::I420, &[(200, 150, 200, 160)]);
        let r = detect_bucket(&frame, W, H, PlanarFormat::I420, BUCKET_MIN_AREA_FULLRES)
            .expect("应找到蓝块");
        // 面积比与全分辨率口径一致:200*160 / (640*480)
        let expect = (200.0 * 160.0) / (640.0 * 480.0);
        assert!(
            (r.area_ratio - expect).abs() < 1e-4,
            "实得 {}",
            r.area_ratio
        );
        // 坐标必须换算回全分辨率,否则死区 15px / 半宽 320 这些常数全错。
        assert_eq!((r.x, r.w), (200, 200));
        assert_eq!((r.y, r.h), (150, 160));
        assert_eq!((r.cx, r.cy), (300, 230));
    }

    #[test]
    fn same_rect_gives_same_ratio_in_i422() {
        // 大核回退路径是 I422。采样率不同(2×1 vs 2×2),但面积比是尺度无关的,
        // 所以 0.90/0.70 这些阈值在两个格式下通用。
        let i420 = synthetic(640, 480, PlanarFormat::I420, &[(200, 150, 200, 160)]);
        let i422 = synthetic(640, 480, PlanarFormat::I422, &[(200, 150, 200, 160)]);
        let a = detect_bucket(&i420, W, H, PlanarFormat::I420, BUCKET_MIN_AREA_FULLRES).unwrap();
        let b = detect_bucket(&i422, W, H, PlanarFormat::I422, BUCKET_MIN_AREA_FULLRES).unwrap();
        assert!((a.area_ratio - b.area_ratio).abs() < 1e-4);
        assert_eq!((a.cx, a.cy), (b.cx, b.cy));
        assert_eq!((a.x, a.y, a.w, a.h), (b.x, b.y, b.w, b.h));
    }

    #[test]
    fn picks_the_largest_blob() {
        let frame = synthetic(
            640,
            480,
            PlanarFormat::I420,
            &[(0, 0, 100, 100), (400, 260, 200, 200)],
        );
        let r = detect_bucket(&frame, W, H, PlanarFormat::I420, BUCKET_MIN_AREA_FULLRES).unwrap();
        assert_eq!(r.cx, 500, "应取大的那块(400..600)");
        assert_eq!(r.w, 200);
    }

    #[test]
    fn connectivity_is_four_connected() {
        // 对角相接 → 两块;边相接 → 一块。色度采样点是 2×2 全分辨率像素,
        // 所以色度上相邻 = 全分辨率上隔 2 像素。
        let diag = synthetic(
            640,
            480,
            PlanarFormat::I420,
            &[(20, 20, 2, 2), (22, 22, 2, 2)],
        );
        let r = detect_bucket(&diag, W, H, PlanarFormat::I420, 1).unwrap();
        assert_eq!(r.area_ratio, 1.0 / (320.0 * 240.0), "只应命中一个采样点");
        // 直接打 find_boxes 看连通域个数更直接。
        let layout = ChromaLayout::for_format(PlanarFormat::I420, W, H);
        assert_eq!(
            find_boxes(
                &build_color_mask(&diag, W, &layout),
                layout.cw,
                layout.ch,
                1
            )
            .len(),
            2
        );

        let edge = synthetic(
            640,
            480,
            PlanarFormat::I420,
            &[(20, 20, 2, 2), (22, 20, 2, 2)],
        );
        assert_eq!(
            find_boxes(
                &build_color_mask(&edge, W, &layout),
                layout.cw,
                layout.ch,
                1
            )
            .len(),
            1
        );
    }

    #[test]
    fn min_area_scales_with_the_chroma_grid() {
        // 1000 全分辨率像素 → 250 个色度采样点。
        let small = synthetic(640, 480, PlanarFormat::I420, &[(100, 100, 30, 30)]); // 900px → 225 采样
        assert!(detect_bucket(&small, W, H, PlanarFormat::I420, BUCKET_MIN_AREA_FULLRES).is_none());
        let big = synthetic(640, 480, PlanarFormat::I420, &[(100, 100, 80, 50)]); // 4000px → 1000 采样
        assert!(detect_bucket(&big, W, H, PlanarFormat::I420, BUCKET_MIN_AREA_FULLRES).is_some());
    }

    #[test]
    fn rejects_short_and_gray_frames() {
        let short = vec![128u8; 1000];
        assert!(detect_bucket(&short, W, H, PlanarFormat::I420, 1).is_none());
        // 全灰:没有任何目标色。
        let gray = vec![128u8; 640 * 480 * 3 / 2];
        assert!(detect_bucket(&gray, W, H, PlanarFormat::I420, 1).is_none());
    }

    #[test]
    fn bucket_color_stats_reads_the_hue_off_a_full_blue_frame() {
        let blue = synthetic(640, 480, PlanarFormat::I420, &[(0, 0, 640, 480)]);
        let (h, s, v, n) =
            bucket_color_stats(&blue, W, H, PlanarFormat::I420).expect("应有有色像素");
        // 纯蓝经 YUV 往返后落在 239~240(定点往返有 ±1 的色相抖动),窗口正中。
        assert!((238..=241).contains(&h), "纯蓝 H≈240,实得 {h}");
        assert!(s >= 250 && v >= 250, "纯蓝应又饱和又亮,实得 S={s} V={v}");
        assert_eq!(n, 320 * 240, "整幅都是目标色,采样数应等于整个色度网格");
    }

    #[test]
    fn bucket_color_stats_ignores_gray() {
        // 全灰 S=0 —— 不该被当成"有色像素"报出来。
        let gray = vec![128u8; 640 * 480 * 3 / 2];
        assert!(bucket_color_stats(&gray, W, H, PlanarFormat::I420).is_none());
    }

    /// 这个才是标定场景:桶其实是橙的(H≈25),检测器看不见它(窗口是蓝 220~260),
    /// 但 `bucket_color_stats` 要能把"它其实是 25 号色"报出来 —— 这就是不开整车
    /// 也能发现"颜色搞错了 / 阈值该挪"的依据。
    #[test]
    fn bucket_color_stats_reports_a_hue_that_detection_rejects() {
        let (oy, ou, ov) = rgb_to_yuv601(255, 106, 0);
        let mut frame = vec![128u8; 640 * 480 * 3 / 2];
        let (w, h) = (640usize, 480usize);
        frame[..w * h].fill(oy);
        for i in 0..(w / 2) * (h / 2) {
            frame[w * h + i] = ou;
            frame[w * h + w * h / 4 + i] = ov;
        }

        assert!(
            detect_bucket(&frame, W, H, PlanarFormat::I420, 1).is_none(),
            "H≈25 落在蓝窗之外,检测器应该看不见"
        );
        let (h, s, v, n) =
            bucket_color_stats(&frame, W, H, PlanarFormat::I420).expect("标定应看得见");
        assert!((20..30).contains(&h), "应报出真实色相约 25,实得 H={h}");
        assert!(s >= 80 && v >= 50);
        assert_eq!(n, 320 * 240);
    }

    /// 暴力 flood fill,用来对拍并查集那份实现。
    fn brute_boxes(mask: &[u8], cw: usize, ch: usize) -> Vec<BucketBox> {
        let mut seen = vec![false; cw * ch];
        let mut out = Vec::new();
        for start in 0..cw * ch {
            if mask[start] == 0 || seen[start] {
                continue;
            }
            seen[start] = true;
            let mut stack = vec![start];
            let (mut x0, mut y0, mut x1, mut y1, mut area) =
                (cw as i32, ch as i32, -1i32, -1i32, 0i32);
            while let Some(i) = stack.pop() {
                let (x, y) = ((i % cw) as i32, (i / cw) as i32);
                area += 1;
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x);
                y1 = y1.max(y);
                if x > 0 && mask[i - 1] != 0 && !seen[i - 1] {
                    seen[i - 1] = true;
                    stack.push(i - 1);
                }
                if (x as usize) + 1 < cw && mask[i + 1] != 0 && !seen[i + 1] {
                    seen[i + 1] = true;
                    stack.push(i + 1);
                }
                if y > 0 && mask[i - cw] != 0 && !seen[i - cw] {
                    seen[i - cw] = true;
                    stack.push(i - cw);
                }
                if (y as usize) + 1 < ch && mask[i + cw] != 0 && !seen[i + cw] {
                    seen[i + cw] = true;
                    stack.push(i + cw);
                }
            }
            out.push(BucketBox {
                x: x0,
                y: y0,
                w: x1 - x0 + 1,
                h: y1 - y0 + 1,
                area,
            });
        }
        out
    }

    #[test]
    fn union_find_matches_brute_force_on_random_masks() {
        // 并查集那两遍扫描是整份移植里最容易写错的地方,用随机掩膜对拍。
        let (cw, ch) = (37usize, 29usize);
        let mut seed = 0x1234_5678u32;
        for round in 0..200 {
            let mut mask = vec![0u8; cw * ch];
            for m in mask.iter_mut() {
                seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                *m = ((seed >> 16) & 1) as u8;
            }
            let mut got = find_boxes(&mask, cw as i32, ch as i32, 1);
            let mut want = brute_boxes(&mask, cw, ch);
            got.sort_by_key(|b| (b.y, b.x, b.w, b.h, b.area));
            want.sort_by_key(|b| (b.y, b.x, b.w, b.h, b.area));
            assert_eq!(got, want, "第 {round} 轮掩膜:连通域不一致");
        }
    }

    // ── 趋近控制 ──────────────────────────────────────────────────────────

    #[test]
    fn approach_holds_a_dead_zone_and_clamps_the_bias() {
        let half = W / 2; // 320
        // 死区内不动舵:off = cx - 320
        assert_eq!(bucket_approach_command(0.1, half, half, 1), (25, 25));
        assert_eq!(bucket_approach_command(0.1, half + 15, half, 1), (25, 25));
        // 出死区:比例转向
        assert_eq!(bucket_approach_command(0.1, half + 16, half, 1), (26, 24));
        // 偏到底:bias 夹在 ±8
        assert_eq!(bucket_approach_command(0.1, W, half, 1), (33, 17));
        assert_eq!(bucket_approach_command(0.1, 0, half, 1), (17, 33));
    }

    /// 两级趋近速度的护栏:低于"推得动整车"下限的取值被抬到下限,制动档不超过
    /// 趋近档 —— 否则制动区里车原地不动,面积不再涨,永远卡在 area_brake~area_deposit。
    #[test]
    fn approach_speeds_clamp_to_the_moving_threshold() {
        let mut cfg = config::BucketConfig::default();
        // 参考的制动档 5:抬到下限,但仍不高于趋近档。
        cfg.approach_speed = 25;
        cfg.brake_speed = 5;
        assert_eq!(approach_speeds(&cfg), (25, MIN_MOVING_SPEED));

        // 连趋近档都低于下限:两档一起抬到下限。
        cfg.approach_speed = 10;
        cfg.brake_speed = 22;
        assert_eq!(approach_speeds(&cfg), (MIN_MOVING_SPEED, MIN_MOVING_SPEED));

        // 制动档反而比趋近档快:压回趋近档(两级退化成一级,至少不会越靠近越快)。
        cfg.approach_speed = 30;
        cfg.brake_speed = 40;
        assert_eq!(approach_speeds(&cfg), (30, 30));

        // 默认值原样通过 —— 护栏不应悄悄改掉标定值。
        let d = config::BucketConfig::default();
        assert_eq!((d.approach_speed, d.brake_speed), approach_speeds(&d));
    }

    /// `[chassis] turn_reverse` 的极性只镜像差速修正，死区/幅值/速度档不变，
    /// 与追球/丢球搜索共用同一份接线补偿。
    #[test]
    fn approach_mirrors_only_the_bias_with_turn_polarity() {
        let half = W / 2; // 320
        // 死区内：直行不受极性影响。
        assert_eq!(bucket_approach_command(0.1, half + 15, half, -1), (25, 25));
        // 出死区：两轮目标镜像，修正幅值不变。
        assert_eq!(bucket_approach_command(0.1, half + 16, half, -1), (24, 26));
        assert_eq!(bucket_approach_command(0.1, W, half, -1), (17, 33));
        assert_eq!(bucket_approach_command(0.1, 0, half, -1), (33, 17));
        // 制动区同样只镜像方向,不拆速度档(已在贴近段:差速只留 ±BUCKET_LOCK_BIAS 的微调)。
        assert_eq!(
            bucket_approach_command(0.80, half + 160, half, -1),
            (20, 24)
        );
    }

    #[test]
    fn approach_creeps_once_in_the_brake_zone() {
        let half = W / 2;
        assert_eq!(bucket_approach_command(0.69, half, half, 1), (25, 25));
        assert_eq!(
            bucket_approach_command(0.70, half, half, 1),
            (22, 22),
            "进入制动区降到蠕行档"
        );
        assert_eq!(bucket_approach_command(0.90, half, half, 1), (22, 22));
        // 制动区已进入贴近段(面积 ≥ BUCKET_LOCK_AREA,第14次修改):桶框出画、桶心读数不可靠,
        // 差速只留微调 —— 两轮都在能动档以上,是向前的小弧,不是原地转,更不会站住。
        assert_eq!(bucket_approach_command(0.80, half + 100, half, 1), (24, 20));
        assert_eq!(bucket_approach_command(0.80, half + 160, half, 1), (24, 20));
        assert_eq!(
            bucket_approach_command(0.80, half + 160, half, 1),
            bucket_approach_command(0.80, W, half, 1)
        );
        let (l, r) = bucket_approach_command(0.80, half + 160, half, 1);
        assert!(
            l.min(r) >= MIN_MOVING_SPEED,
            "贴近段两轮都在能动档以上,整车不会死住"
        );
        // 满幅差速只在贴近之前(参考的 spd=5 会让内轮反转成 13/-3,两轮都低于能动下限)。
        assert_eq!(bucket_approach_command(0.30, half + 160, half, 1), (33, 17));
    }

    // ── 状态机 ────────────────────────────────────────────────────────────

    fn bucket_frame() -> Vec<u8> {
        // 够大的一块目标色,面积比 ≈ 0.92 > BUCKET_AREA_DEPOSIT。
        synthetic(640, 480, PlanarFormat::I420, &[(0, 0, 620, 460)])
    }

    fn small_bucket_frame() -> Vec<u8> {
        // 面积比 ≈ 0.10,看得见但还很远。
        synthetic(640, 480, PlanarFormat::I420, &[(280, 200, 80, 80)])
    }

    fn no_bucket_frame() -> Vec<u8> {
        vec![128u8; 640 * 480 * 3 / 2]
    }

    struct Rig {
        track: BucketTrack,
        motor: Motor,
        arm: Arm,
    }

    impl Rig {
        fn new() -> Self {
            Self {
                track: BucketTrack::default(),
                motor: Motor::mock(),
                arm: Arm::mock(),
            }
        }

        fn step(&mut self, frame: &[u8], now: Instant) -> BucketOutcome {
            self.track.step(
                FrameView {
                    pixels: frame,
                    width: 640,
                    height: 480,
                    planar: PlanarFormat::I420,
                },
                &mut self.motor,
                &mut self.arm,
                now,
            )
        }
    }

    #[test]
    fn idle_until_started() {
        let mut rig = Rig::new();
        assert!(!rig.track.is_active());
        assert_eq!(
            rig.step(&bucket_frame(), Instant::now()),
            BucketOutcome::Finished
        );
        rig.track.start();
        assert!(rig.track.is_active());
        assert_eq!(rig.track.phase(), BucketPhase::Find);
    }

    #[test]
    fn start_and_search_immediately_commands_left_spin() {
        let mut cfg = config::BucketConfig::default();
        cfg.search_direction = config::BucketSearchDirection::Left;
        cfg.search_speed = 48;
        // 正常极性 (+1): 左轮负、右轮正 = 左转；反接极性 (-1): 镜像。
        assert_eq!(search_wheels(&cfg, 1), (-48, 48));
        assert_eq!(search_wheels(&cfg, -1), (48, -48));
        cfg.search_direction = config::BucketSearchDirection::Right;
        assert_eq!(search_wheels(&cfg, 1), (48, -48));
    }

    #[test]
    fn find_needs_three_consecutive_sightings() {
        let mut rig = Rig::new();
        let now = Instant::now();
        rig.track.start();
        let frame = small_bucket_frame();

        rig.step(&frame, now);
        assert_eq!(rig.track.phase(), BucketPhase::Find, "1 帧不够");
        rig.step(&frame, now);
        assert_eq!(rig.track.phase(), BucketPhase::Find, "2 帧不够");
        rig.step(&frame, now);
        assert_eq!(rig.track.phase(), BucketPhase::Approaching, "第 3 帧才确认");

        // 中间丢一帧 → 计数清零,重新数 3 帧。
        let mut rig = Rig::new();
        rig.track.start();
        rig.step(&frame, now);
        rig.step(&no_bucket_frame(), now);
        assert_eq!(rig.track.confirm_count(), 0);
        rig.step(&frame, now);
        rig.step(&frame, now);
        assert_eq!(
            rig.track.phase(),
            BucketPhase::Find,
            "丢过一帧后要重新数满 3 帧"
        );
    }

    #[test]
    fn approach_holds_then_gives_up_after_the_lost_grace() {
        let mut rig = Rig::new();
        let now = Instant::now();
        rig.track.start();
        let frame = small_bucket_frame();
        for _ in 0..BUCKET_CONFIRM_CNT {
            rig.step(&frame, now);
        }
        assert_eq!(rig.track.phase(), BucketPhase::Approaching);

        // 宽限期内:站住等,不回退。
        for _ in 0..BUCKET_LOST_FRAMES {
            rig.step(&no_bucket_frame(), now);
        }
        assert_eq!(
            rig.track.phase(),
            BucketPhase::Approaching,
            "10 帧内不该放弃"
        );
        // 第 11 帧 → 退回搜索。
        rig.step(&no_bucket_frame(), now);
        assert_eq!(rig.track.phase(), BucketPhase::Find);

        // 重新看到桶即清零丢失计数。
        let mut rig2 = Rig::new();
        rig2.track.start();
        for _ in 0..BUCKET_CONFIRM_CNT {
            rig2.step(&frame, now);
        }
        rig2.step(&no_bucket_frame(), now);
        assert_eq!(rig2.track.lost_count(), 1);
        rig2.step(&frame, now);
        assert_eq!(rig2.track.lost_count(), 0);
    }

    /// 第16次修改:已经贴到桶前(面积比 ≥ `BUCKET_CLOSE_AREA`)才丢的,不停车重找 —— 按制动档直走
    /// 继续贴,盲走满 `BUCKET_CLOSE_BLIND_MS`(墙钟,与帧率无关)还看不到就直接开爪;盲走途中又看到
    /// 照常逼近、计时重来;还没贴近就丢的仍是旧行为(见上一个测试)。
    #[test]
    fn close_range_loss_keeps_closing_and_then_deposits() {
        let mut rig = Rig::new();
        let now = Instant::now();
        rig.track.start();
        // 桶占画面一半(半宽、满高 → 面积比 0.50):还没到投桶线 0.65。
        let close = synthetic(640, 480, PlanarFormat::I420, &[(160, 0, 320, 480)]);
        for _ in 0..BUCKET_CONFIRM_CNT {
            rig.step(&close, now);
        }
        assert_eq!(rig.track.phase(), BucketPhase::Approaching);
        assert!(!rig.track.close_seen(), "还在确认期,不算贴近");
        rig.step(&close, now);
        assert!(rig.track.close_seen(), "逼近中看到面积比 0.50:已经贴到桶前");

        // 丢了:不刹停、不退回搜索,直走继续贴(帧间隔按调试模式的 100ms 喂)。盲走从第一帧丢失起算。
        let at = |ms: u64| now + Duration::from_millis(ms);
        let mut t = 0u64;
        while t + 100 < 100 + BUCKET_CLOSE_BLIND_MS {
            t += 100;
            rig.step(&no_bucket_frame(), at(t));
            assert_eq!(rig.track.phase(), BucketPhase::Approaching, "{t}ms:丢了不重找");
            let (l, r) = rig.track.last_drive();
            assert!(l > 0 && l == r, "{t}ms:盲走应当是直走,实得 L={l} R={r}");
        }
        assert_eq!(t, 700, "盲走满 700ms 的前一帧(起算后 600ms)还在走");
        // 盲走时间到了还看不到:刹住、开爪。
        rig.step(&no_bucket_frame(), at(100 + BUCKET_CLOSE_BLIND_MS));
        assert!(
            matches!(rig.track.phase(), BucketPhase::Braking { .. }),
            "盲走够了直接投,实得 {:?}",
            rig.track.phase()
        );
        assert_eq!(rig.track.last_drive(), (0, 0));

        // 盲走途中又看到:清丢失计数、计时重来,照常逼近。
        let mut again = Rig::new();
        again.track.start();
        for _ in 0..BUCKET_CONFIRM_CNT {
            again.step(&close, now);
        }
        again.step(&close, now);
        again.step(&no_bucket_frame(), at(600));
        assert_eq!(again.track.lost_count(), 1);
        again.step(&close, at(650));
        assert_eq!(again.track.lost_count(), 0);
        assert_eq!(again.track.phase(), BucketPhase::Approaching);
        // 又丢:刚才那 600ms 不算,重新盲走满 700ms 才投。
        again.step(&no_bucket_frame(), at(700));
        assert_eq!(again.track.phase(), BucketPhase::Approaching);
        again.step(&no_bucket_frame(), at(700 + BUCKET_CLOSE_BLIND_MS - 1));
        assert_eq!(again.track.phase(), BucketPhase::Approaching, "差 1ms 都不该投");
        again.step(&no_bucket_frame(), at(700 + BUCKET_CLOSE_BLIND_MS));
        assert!(matches!(again.track.phase(), BucketPhase::Braking { .. }));
    }

    #[test]
    fn deposit_sequence_advances_on_timestamps() {
        let mut rig = Rig::new();
        let now = Instant::now();
        rig.track.start();
        let frame = small_bucket_frame();
        for _ in 0..BUCKET_CONFIRM_CNT {
            rig.step(&frame, now);
        }

        // 够近 → 硬刹。
        rig.step(&bucket_frame(), now);
        let BucketPhase::Braking { until } = rig.track.phase() else {
            panic!("期望 Braking,实得 {:?}", rig.track.phase());
        };
        assert_eq!(until - now, Duration::from_millis(BUCKET_BRAKE_MS));
        // 刹车期间不动地方。
        rig.step(&bucket_frame(), now + Duration::from_millis(1));
        assert!(matches!(rig.track.phase(), BucketPhase::Braking { .. }));

        // 刹完 → 松爪。
        let t1 = until;
        rig.step(&bucket_frame(), t1);
        let BucketPhase::DepositRelease { until: t2 } = rig.track.phase() else {
            panic!("期望 DepositRelease,实得 {:?}", rig.track.phase());
        };
        assert_eq!(t2 - t1, Duration::from_millis(BUCKET_DEPOSIT_MS));

        // 松爪等够 → 归位。
        rig.step(&bucket_frame(), t2);
        let BucketPhase::DepositHome {
            until: t3,
            then_backoff,
        } = rig.track.phase()
        else {
            panic!("期望 DepositHome,实得 {:?}", rig.track.phase());
        };
        assert!(then_backoff);
        assert_eq!(t3 - t2, Duration::from_millis(BUCKET_HOME_MS));

        // 归位等够 → 倒退一小段(按帧定时,和其它段同一套写法)。
        rig.step(&bucket_frame(), t3);
        let BucketPhase::Backoff {
            until: t4,
            then_home,
        } = rig.track.phase()
        else {
            panic!("期望 Backoff,实得 {:?}", rig.track.phase());
        };
        assert!(!then_home);
        assert_eq!(t4 - t3, Duration::from_millis(BUCKET_DEPOSIT_BACKOFF_MS));
        // 倒退期间还没收工(控制权还在桶流程手里)。
        assert_eq!(
            rig.step(&bucket_frame(), t4 - Duration::from_millis(1)),
            BucketOutcome::Busy
        );

        // 倒退到点 → 收工,状态清干净。
        assert_eq!(rig.step(&bucket_frame(), t4), BucketOutcome::Finished);
        assert!(!rig.track.is_active());
        assert_eq!(rig.track.confirm_count(), 0);
        assert_eq!(rig.track.lost_count(), 0);
    }

    /// `backoff_before_home` 开关：放球后应先倒车离开桶壁再收臂，避免贴桶干涉。
    #[test]
    fn backoff_before_home_orders_backoff_before_arm_retract() {
        let mut cfg = config::Config::default();
        cfg.bucket.backoff_before_home = true;
        cfg.bucket.deposit_backoff_ms = 400;
        cfg.bucket.home_ms = 500;

        let step_cfg = |rig: &mut Rig, frame: &[u8], now: Instant| {
            rig.track.step_with_config(
                FrameView {
                    pixels: frame,
                    width: 640,
                    height: 480,
                    planar: PlanarFormat::I420,
                },
                &mut rig.motor,
                &mut rig.arm,
                now,
                cfg,
            )
        };

        let mut rig = Rig::new();
        let now = Instant::now();
        rig.track.start();
        let frame = small_bucket_frame();
        for _ in 0..BUCKET_CONFIRM_CNT {
            step_cfg(&mut rig, &frame, now);
        }
        step_cfg(&mut rig, &bucket_frame(), now);
        let BucketPhase::Braking { until: t1 } = rig.track.phase() else {
            panic!("期望 Braking");
        };
        step_cfg(&mut rig, &bucket_frame(), t1);
        let BucketPhase::DepositRelease { until: t2 } = rig.track.phase() else {
            panic!("期望 DepositRelease");
        };
        // 松爪后应直接进入 Backoff(then_home=true)，而不是先 DepositHome。
        step_cfg(&mut rig, &bucket_frame(), t2);
        let BucketPhase::Backoff {
            until: t3,
            then_home,
        } = rig.track.phase()
        else {
            panic!("期望先 Backoff，实得 {:?}", rig.track.phase());
        };
        assert!(then_home);
        assert_eq!(t3 - t2, Duration::from_millis(400));
        // 倒车结束后进入 DepositHome(then_backoff=false)。
        assert_eq!(step_cfg(&mut rig, &bucket_frame(), t3), BucketOutcome::Busy);
        let BucketPhase::DepositHome {
            until: t4,
            then_backoff,
        } = rig.track.phase()
        else {
            panic!("期望倒车后 DepositHome，实得 {:?}", rig.track.phase());
        };
        assert!(!then_backoff);
        assert_eq!(t4 - t3, Duration::from_millis(500));
        // 归位完成后结束放球流程。
        assert_eq!(step_cfg(&mut rig, &bucket_frame(), t4), BucketOutcome::Finished);
        assert!(!rig.track.is_active());
    }

    /// 倒退只是“放球尾部”的一段:`deposit_backoff_ms = 0` 时不排这一段、直接收工。
    #[test]
    fn deposit_backoff_phase_is_skipped_when_zero() {
        let now = Instant::now();
        assert_eq!(deposit_backoff_phase(0, now, false), None);
        assert_eq!(
            deposit_backoff_phase(300, now, false),
            Some(BucketPhase::Backoff {
                until: now + Duration::from_millis(300),
                then_home: false,
            })
        );
        assert_eq!(
            deposit_backoff_phase(300, now, true),
            Some(BucketPhase::Backoff {
                until: now + Duration::from_millis(300),
                then_home: true,
            })
        );
        // 缺省是真退,不是 0。
        assert!(config::BucketConfig::default().deposit_backoff_ms > 0);
    }

    #[test]
    fn deposit_runs_to_completion_after_the_bucket_leaves_view() {
        // 放球途中就算桶离开视野也必须走完,不能退回去搜索 —— 球已经在桶口了。
        let mut rig = Rig::new();
        let now = Instant::now();
        rig.track.start();
        let frame = small_bucket_frame();
        for _ in 0..BUCKET_CONFIRM_CNT {
            rig.step(&frame, now);
        }
        rig.step(&bucket_frame(), now);
        let mut t = now;
        while rig.track.is_active() {
            t += Duration::from_millis(50);
            rig.step(&no_bucket_frame(), t);
        }
        assert_eq!(rig.track.phase(), BucketPhase::Idle);
    }

    // ── 第13次修改:定点扫桶 + 对正再贴桶 ────────────────────────────────────

    fn scan_cfg() -> config::Config {
        let mut cfg = config::Config::default();
        cfg.chassis.scan_spin_ms = 0;
        cfg.chassis.scan_dwell_ms = 0;
        cfg
    }

    fn step_cfg(rig: &mut Rig, frame: &[u8], cfg: config::Config) -> BucketOutcome {
        rig.track.step_with_config(
            FrameView {
                pixels: frame,
                width: 640,
                height: 480,
                planar: PlanarFormat::I420,
            },
            &mut rig.motor,
            &mut rig.arm,
            Instant::now(),
            cfg,
        )
    }

    /// 找桶不再连续快转,而是"转一拍、停稳至少两帧":起扫先看清眼前,每两帧才起一拍;
    /// 满一圈没见桶倒一下再扫(一圈按 `scan_steps_per_turn` 算,第 15 次修改起不再等两圈)。
    #[test]
    fn find_scans_in_steps_and_reverses_after_a_full_turn() {
        let mut rig = Rig::new();
        let mut cfg = scan_cfg();
        cfg.chassis.scan_steps_per_turn = 2;
        rig.track.start();
        let empty = no_bucket_frame();
        step_cfg(&mut rig, &empty, cfg);
        assert_eq!(rig.track.scan.turn_steps(), 0, "第一帧不起转:先看清眼前");
        step_cfg(&mut rig, &empty, cfg);
        assert_eq!(rig.track.scan.turn_steps(), 1, "停稳两帧后转了第一拍");
        step_cfg(&mut rig, &empty, cfg);
        assert_eq!(
            (rig.track.scan.turn_steps(), rig.track.scan.moves()),
            (1, 0),
            "第二拍还没停稳"
        );
        step_cfg(&mut rig, &empty, cfg);
        assert_eq!(
            (rig.track.scan.turn_steps(), rig.track.scan.moves()),
            (2, 1),
            "一圈(2 拍)没见桶:倒一下"
        );
        for _ in 0..3 {
            step_cfg(&mut rig, &empty, cfg);
        }
        assert_eq!(
            (rig.track.scan.turn_steps(), rig.track.scan.moves()),
            (3, 1),
            "倒完重新看清眼前,再转第三拍"
        );
        step_cfg(&mut rig, &empty, cfg);
        assert_eq!(
            (rig.track.scan.turn_steps(), rig.track.scan.moves()),
            (4, 2),
            "再满一圈再倒一次"
        );
        assert_eq!(rig.track.phase(), BucketPhase::Find);
    }

    /// 找桶起手"回到来时的桶":按提示的方向不停看连续转指定时长,转完刹住、停稳看清眼前,折合的
    /// 拍数计入本轮(满一圈才挪车);时长为 0 就是普通扫描,起扫不等。
    #[test]
    fn return_jump_spins_then_looks_before_the_stepped_scan() {
        let mut rig = Rig::new();
        let t0 = Instant::now();
        rig.track.start_and_search_with_hint(
            &mut rig.motor,
            None,
            Some(config::BucketSearchDirection::Left),
            5,
            750,
        );
        assert!(
            t0.elapsed() >= Duration::from_millis(740),
            "连续转的时长按墙钟计,实际 {:?}",
            t0.elapsed()
        );
        assert_eq!(
            rig.track.scan.turn_steps(),
            3,
            "750ms 按 300ms 一拍折合 3 拍(四舍五入),计入本轮"
        );
        assert!(
            rig.track.scan.dwell_left_ms().unwrap_or(0) >= 200,
            "转完先停稳(默认 280ms)看清眼前"
        );

        let mut rig = Rig::new();
        rig.track.start_and_search_with_hint(
            &mut rig.motor,
            None,
            Some(config::BucketSearchDirection::Right),
            4,
            200,
        );
        assert_eq!(rig.track.scan.turn_steps(), 1, "200ms 折合 1 拍");

        let mut plain = Rig::new();
        plain.track.start_and_search(&mut plain.motor);
        assert_eq!(plain.track.scan.turn_steps(), 0, "普通扫描不预转");
        assert_eq!(plain.track.scan.dwell_left_ms(), Some(0), "抓完球车本来就停着:不再额外等");
    }

    /// 桶心偏离中线且已到约 0.6m 内:先停住、原地转脉冲对正,脉冲之后要等读数连续稳定再量,
    /// 对正到中线之前不发趋近指令。桶已经太近(面积 ≥ 0.40)或还很远(面积 < 0.20)时不在桶前原地转。
    #[test]
    fn approach_pivots_to_center_before_closing_in() {
        let mut rig = Rig::new();
        let now = Instant::now();
        rig.track.start();
        // 桶偏左 174px、面积 0.21(约 0.6m)。
        let off_center = synthetic(640, 480, PlanarFormat::I420, &[(20, 100, 252, 252)]);
        for _ in 0..BUCKET_CONFIRM_CNT {
            rig.step(&off_center, now);
        }
        assert_eq!(rig.track.phase(), BucketPhase::Approaching);
        // 第一个趋近帧:对正脉冲(原地把桶心转向中线),不前进;脉冲之后进入静置。
        rig.step(&off_center, now);
        assert!(!rig.track.align.done);
        assert!(rig.track.align.until.is_some(), "脉冲之后进入静置");
        assert_eq!(rig.track.align.pivots, 1);
        // 静置期间只刹车,不趋近。
        assert_eq!(rig.step(&off_center, now), BucketOutcome::Busy);
        std::thread::sleep(Duration::from_millis(BUCKET_ALIGN_SETTLE_MS + 40));
        // 最短静置过了,但偏差还在变(车还在余转 / 平滑值还没跟上):照样不量、不发下一发。
        let centered = synthetic(640, 480, PlanarFormat::I420, &[(194, 100, 252, 252)]);
        let mut t = Instant::now();
        assert_eq!(rig.step(&centered, t), BucketOutcome::Busy);
        assert_eq!(rig.track.align.pivots, 1, "偏差一帧跳了 87px:车还在动,不发下一发");
        // 桶心到了中线:平滑值几帧跟上、连续两帧稳定后放行,之后不再停。
        for _ in 0..12 {
            std::thread::sleep(Duration::from_millis(60));
            t = Instant::now();
            rig.step(&centered, t);
            if rig.track.align.done {
                break;
            }
        }
        assert!(rig.track.align.done, "对正后不再停");
        assert_eq!(rig.track.phase(), BucketPhase::Approaching);
        assert!(rig.track.align.until.is_none());

        // 已经很近(面积 0.42、桶心偏 120px):不在桶前原地转,交给趋近的比例差速。
        let mut near = Rig::new();
        near.track.start();
        let big_off = synthetic(640, 480, PlanarFormat::I420, &[(20, 60, 360, 360)]);
        for _ in 0..BUCKET_CONFIRM_CNT {
            near.step(&big_off, now);
        }
        near.step(&big_off, now);
        assert!(near.track.align.until.is_none() && !near.track.align.done);

        // 还很远(面积 0.03、桶心偏 250px):同样不原地转,边走边修。
        let mut far = Rig::new();
        far.track.start();
        let small_off = synthetic(640, 480, PlanarFormat::I420, &[(20, 200, 100, 100)]);
        for _ in 0..BUCKET_CONFIRM_CNT {
            far.step(&small_off, now);
        }
        far.step(&small_off, now);
        assert!(far.track.align.until.is_none() && !far.track.align.done);
    }

    /// 第14次修改:对正是闭环 —— 转不动就加转速;转起来了就用实测增益反推下一发时长,只转剩余的 85%。
    #[test]
    fn align_learns_the_pivot_gain_and_boosts_when_stuck() {
        let chassis = config::ChassisConfig::default();
        let mut motor = Motor::mock();
        let area = 0.21;
        let settle = Duration::from_millis(BUCKET_ALIGN_SETTLE_MS + 40);

        // 第一发:偏 200px,按初值增益 0.8px/ms → 57ms 死区 + 200×0.85/0.8 = 270 → 夹到上限 220ms,不加成。
        let mut track = BucketTrack::default();
        assert!(track
            .align_offcenter(&mut motor, Instant::now(), -200, area, &chassis));
        assert_eq!(track.align.last, Some((-200, BUCKET_ALIGN_MAX_MS)));
        assert_eq!(track.align.boost, 0);
        // 最短静置期之内不量:偏差变了也不发下一发。
        let early = Instant::now();
        assert!(track.align_offcenter(&mut motor, early, -100, area, &chassis));
        assert_eq!(track.align.pivots, 1);
        std::thread::sleep(settle);
        // 停稳之后:偏差还在变的那一帧不算稳定,连续两帧不变才量。
        let still = Instant::now();
        assert!(track.align_offcenter(&mut motor, still, -60, area, &chassis));
        assert_eq!(track.align.pivots, 1, "偏差一帧变了 40px:车还在余转,不发下一发");
        assert!(track.align_offcenter(&mut motor, still, -60, area, &chassis));
        assert_eq!(track.align.pivots, 1, "才稳定一帧");
        // 第16次修改:增益按扣掉死区后真正在转的时长算 —— 上一发转了 140px / (220−57)ms = 0.86px/ms
        // (和初值 0.8 各半 → 0.83):第二发 = 57ms 死区 + 60×0.85/0.83 ≈ 118ms。
        assert!(track.align_offcenter(&mut motor, still, -60, area, &chassis));
        assert_eq!(track.align.pivots, 2);
        let (_, second_ms) = track.align.last.unwrap();
        assert!(
            (112..=126).contains(&second_ms),
            "按实测增益反推,约 118ms,实际 {second_ms}"
        );

        // 学到的增益偏大时(偏差 50px、增益 2.0 → 57 + 21ms)也要夹到下限 80ms —— 50ms 的脉冲破不了
        // 静摩擦,12-20 实测连打 6 发都在空转。
        let mut tiny = BucketTrack::default();
        tiny.align.gain = 2.0;
        assert!(tiny.align_offcenter(&mut motor, Instant::now(), 50, area, &chassis));
        assert_eq!(tiny.align.last, Some((50, BUCKET_ALIGN_MIN_MS)));
        assert!(BUCKET_ALIGN_MIN_MS > BUCKET_ALIGN_DEAD_MS);

        // 转不动(停稳后偏差几乎没变)的分支:转速加一档。
        let mut stuck = BucketTrack::default();
        assert!(stuck
            .align_offcenter(&mut motor, Instant::now(), 200, area, &chassis));
        assert_eq!(stuck.align.boost, 0);
        std::thread::sleep(settle);
        let t = Instant::now();
        assert!(stuck.align_offcenter(&mut motor, t, 195, area, &chassis));
        assert_eq!(stuck.align.boost, 0, "第一帧只是记下基准,不下结论");
        assert!(stuck.align_offcenter(&mut motor, t, 195, area, &chassis));
        assert_eq!(stuck.align.boost, 0, "才稳定一帧,不下结论");
        assert!(stuck.align_offcenter(&mut motor, t, 195, area, &chassis));
        assert_eq!(
            stuck.align.boost, BUCKET_ALIGN_STALL_STEP,
            "停稳了偏差只变了 5px:静摩擦没破,下一发提速"
        );
        assert_eq!(stuck.align.pivots, 2);
    }

    /// 第14次修改:贴近阶段(面积 ≥ BUCKET_LOCK_AREA)不再追着抖动的桶心打大差速,只留微调直线贴上去。
    #[test]
    fn approach_goes_straight_in_once_close() {
        let half = W / 2;
        let (far_l, far_r) = bucket_approach_command(0.30, half + 300, half, 1);
        assert_eq!((far_l - far_r).abs(), 16, "还远:偏差 ±8 的满幅修正");
        let (near_l, near_r) = bucket_approach_command(0.40, half + 300, half, 1);
        assert_eq!(
            (near_l - near_r).abs(),
            2 * BUCKET_LOCK_BIAS as i32,
            "贴近:差速压到 ±BUCKET_LOCK_BIAS"
        );
        assert!(near_l > 0 && near_r > 0, "两轮都向前,不是原地转");
    }

    /// 第14次修改:远桶(面积 < BUCKET_FAR_AREA)走一拍停一拍 —— 盲走的一拍里检不出桶不算丢;
    /// 走完刹住,停稳看够两帧才起下一拍。
    #[test]
    fn far_bucket_is_approached_in_stop_and_go_steps() {
        let mut rig = Rig::new();
        let now = Instant::now();
        rig.track.start();
        // 76×76:面积比 0.019,约 1.5m 外(12-19 晚第 1 轮:这种距离行驶中检不出)。
        let far_frame = synthetic(640, 480, PlanarFormat::I420, &[(280, 200, 76, 76)]);
        for _ in 0..BUCKET_CONFIRM_CNT {
            rig.step(&far_frame, now);
        }
        assert_eq!(rig.track.phase(), BucketPhase::Approaching);
        rig.step(&far_frame, now);
        rig.step(&far_frame, now);
        assert!(!rig.track.far_driving(now), "还没停稳看够:不起步");
        std::thread::sleep(Duration::from_millis(BUCKET_FAR_LOOK_MS + 30));
        let t = Instant::now();
        rig.step(&far_frame, t);
        assert!(rig.track.far_driving(t), "看够两帧:朝桶盲走一拍");
        // 盲走的一拍里行驶中检不出桶:照走,不算丢。
        rig.step(&no_bucket_frame(), t);
        assert_eq!(rig.track.lost_count(), 0);
        assert_eq!(rig.track.phase(), BucketPhase::Approaching);
        // 这一拍走完还没看到桶:刹住,这时才开始数丢帧。
        let later = t + Duration::from_millis(BUCKET_FAR_DRIVE_MS + 1);
        rig.step(&no_bucket_frame(), later);
        assert!(!rig.track.far_driving(later));
        assert_eq!(rig.track.lost_count(), 1);
        // 又看到了:回到"停住看"。
        rig.step(&far_frame, later);
        assert!(!rig.track.far_driving(later));
        assert_eq!(rig.track.lost_count(), 0);
        // 桶近了(面积过了远线):恢复连续趋近。
        let near = synthetic(640, 480, PlanarFormat::I420, &[(280, 200, 140, 140)]);
        rig.step(&near, later);
        assert!(!rig.track.far_driving(later));
    }
}
