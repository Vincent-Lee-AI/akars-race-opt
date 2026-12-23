//! 运行时控制参数:底盘运动、抓取时序、机械臂姿势、电机映射。
//!
//! 这些参数过去写死在 `robot.rs` / `arm.rs` 的 `const` 上,改一次就得重新编译。
//! 现在把它们外置到一份 TOML 配置(板端默认 `/root/akars.toml`),启动时读一次并
//! 装进全局 [`OnceLock`];调参只改配置文件、不用重编译。
//!
//! 设计要点:
//! - 默认值直接取自 `robot.rs` / `arm.rs` / `bucket.rs` 里原来的 `const`(单一真值来
//!   源),所以文件缺失、解析失败或字段缺省时逐项回退,行为与旧版本完全一致。
//! - 目标桶色只暴露颜色名(`[bucket] bucket_color = "blue"`);色相窗口、饱和度/亮度
//!   下限这些检测内情留在 `bucket.rs` 的预设表里,不摆到配置文件上。
//! - 控制函数通过 [`get`] 读取,不改签名;[`get`] 在未 [`init`] 时返回默认值,
//!   因此单元测试无需初始化即可确定性地跑到默认参数上。

use crate::arm::{
    ANGLE_MAX, GRAB_CLOSE_TOLERANCE_DEG, GRAB_VERIFY, ID2_ANGLE_CLOSE, ID2_ANGLE_OPEN, PULSE_MAX,
    PULSE_MIN, SERVO0_GRAB, SERVO0_LIFT, SERVO0_READY, SERVO1_GRAB, SERVO1_LIFT, SERVO1_READY,
};
use crate::bucket::{
    BUCKET_APPROACH_SPD, BUCKET_AREA_BRAKE, BUCKET_AREA_DEPOSIT, BUCKET_BRAKE_MS, BUCKET_BRAKE_SPD,
    BUCKET_CENTER_DEAD_ZONE, BUCKET_CONFIRM_CNT, BUCKET_DEPOSIT_BACKOFF_MS, BUCKET_DEPOSIT_MS,
    BUCKET_HOME_MS, BUCKET_K_TURN, BUCKET_LOST_FRAMES, BUCKET_MAX_BIAS, BUCKET_MIN_AREA_FULLRES,
    BUCKET_SEARCH_SPD,
};
use crate::motor::MotorConfig;
use crate::robot::{
    AREA_FILTER_ALPHA, BACKWARD_SPEED, BRAKE_TRAVEL_MARGIN, CENTER_MARGIN, CHASE_FAR_AREA,
    CHASE_MID_AREA, CHASE_SPEED_FAR, CHASE_SPEED_MID, CHASE_SPEED_NEAR, CORRECT_SETTLE_MS,
    GRAB_AIM_OFFSET_PX, GRAB_AREA, GRAB_AREA_MAX, GRAB_BACKOFF_MS, GRAB_CLOSE_MS, GRAB_CONFIRM_MS,
    GRAB_FIRE_MAX_SPEED, GRAB_FIRE_MAX_SWING_PX, GRAB_HOME_MS, GRAB_HYSTERESIS_FRAC,
    GRAB_RELEASE_MS, GRAB_SETTLE_MS, GRAB_STOP_AREA, GRAB_TURN_COUNT,
    GRAB_TURN_GAP_MS, GRAB_TURN_MS, GRAB_TURN_SPEED, IDLE_SPEED, LANE_BREAK_PX, LOST_GRACE_FRAMES,
    MARGIN_PROXIMITY_GAIN, NEAR_PULSE_MAX_MS, NEAR_PULSE_MIN_MS, PIVOT_OFFSET_PX,
    PIVOT_STALL_BOOST_MAX, PROXIMITY_DAMP_MIN, REFERENCE_FRAME_WIDTH, RETURN_JUMP_LEAD_DEG,
    SCAN_DWELL_MS, SCAN_SPIN_MS, SCAN_SPEED, SCAN_STEPS_PER_TURN,
    STUCK_BACKOFF_MS, STUCK_TIMEOUT_MS, STUCK_WATCH_Z_M, TURN_INPLACE_AREA,
    TURN_PULSE_GAIN_MS, TURN_PULSE_MAX_MS, TURN_PULSE_MIN_MS, TURN_PULSE_SPEED,
    TURN_PULSE_SPEED_DIFF,
};
use serde::Deserialize;
use std::path::Path;
use std::sync::OnceLock;

/// 底盘运动参数:直线锁定、修正脉冲、接近速度分级、搜索/后退等。
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(default)]
pub struct ChassisConfig {
    /// 参考帧宽度,像素类阈值以此为基准按分辨率缩放。
    pub reference_frame_width: f32,
    /// 基础中心死区(像素,基于 reference_frame_width)。
    pub center_margin: i32,
    /// 中心死区随接近放大的系数。
    pub margin_proximity_gain: f32,
    /// 车道滞环的跑偏判定阈值(像素)。
    pub lane_break_px: i32,
    /// 原地转修正脉冲的转向幅值(角速度)。
    pub turn_pulse_speed: i32,
    /// 差速段(远处)修正脉冲的转向幅值,比原地转轻一档。
    pub turn_pulse_speed_diff: i32,
    /// 修正脉冲时长增益:时长 = 增益 × 归一化偏差 × 接近阻尼。
    pub turn_pulse_gain_ms: f32,
    /// 修正脉冲时长下限(克服静摩擦的最短时长)。
    pub turn_pulse_min_ms: u64,
    /// 修正脉冲时长上限。
    pub turn_pulse_max_ms: u64,
    /// 原地转(近距/大方位角对准)脉冲的时长下限。控制帧约 55ms:下限 65ms 的脉冲实际占 2 帧,
    /// 一次就转过头(标定仿真约 0.13rad ≈ 70px,而车道阈值只有 24px),球在画面里左右摆;
    /// 取到一帧以内(<55ms)则每个脉冲恰好 1 帧,转角减半,直道/爬行帧也多出一帧。
    /// 行驶中的差速修正仍用 `turn_pulse_min_ms`。
    pub turn_pulse_min_inplace_ms: u64,
    /// 第14次修改:近距原地转脉冲(按墙钟定时)的时长下限/上限。时长与偏差成正比,夹在这两个值之间;
    /// 超过上限的(大方位角对准)仍走逐帧相位。原先这类脉冲的通电时间是一个整帧周期(55~180ms),
    /// 一发让球心走 60~350px,修 25~55px 的偏差必然过冲。短脉冲转不动(偏差不变化)时把下限调回 45~55。
    pub near_pulse_min_ms: u64,
    pub near_pulse_max_ms: u64,
    /// 脉冲后的静置时长(相位裕度,等转动惯性停稳)。
    pub correct_settle_ms: u64,
    /// 预测刹车的收油余量(以“一帧行程”为单位)。
    pub brake_travel_margin: f32,
    /// 接近阻尼下限:球越近脉冲压得越短,此处为下限。
    pub proximity_damp_min: f32,
    /// 原地转的面积阈值:area_ratio ≥ 此值时丢掉前进分量。
    pub turn_inplace_area: f32,
    /// 远/中分级的面积阈值:小于此值用 FAR 档。
    pub chase_far_area: f32,
    /// 中/近分级的面积阈值:小于此值用 MID 档。
    pub chase_mid_area: f32,
    /// 远处接近速度（闭环纵向上限参考）。
    pub chase_speed_far: i32,
    /// 中处接近速度。
    pub chase_speed_mid: i32,
    /// 近处接近速度（闭环起步前馈基准，高于静摩擦下限）。
    pub chase_speed_near: i32,
    /// 纵向闭环最大巡航速度（米/秒）。
    pub chase_v_max: f32,
    /// 纵向闭环平方根制动减速度（米/秒²）。
    pub chase_brake_decel: f32,
    /// 纵向闭环底盘滑行滞后补偿时间（秒）。
    pub chase_brake_lag_s: f32,
    /// 纵向闭环速度前馈增益（cmd 单位 / (m/s)）。
    pub chase_kff_v: f32,
    /// 纵向闭环速度比例增益（cmd 单位 / (m/s)）。
    pub chase_kp_v: f32,
    /// 横向闭环比例增益（cmd 单位 / px，640 宽基准）。
    pub chase_steer_kp: f32,
    /// 横向闭环微分阻尼增益（cmd 单位 / (px/s)，640 宽基准）。
    pub chase_steer_kd: f32,
    /// 横向闭环最大转向差速幅值（cmd 单位）。
    pub chase_steer_max: i32,
    /// 横向闭环激活态最小转向差速下限（克服静摩擦，cmd 单位）。
    pub chase_steer_min: i32,
    /// 横向施密特退出死区（像素，640 宽基准）。
    pub chase_steer_exit_px: i32,
    /// 相机等效距离换算常数 `C = z * sqrt(area)`（米）。
    pub chase_dist_scale: f32,
    /// 丢球后原地慢转搜索的速度。
    pub idle_speed: i32,
    /// 太近时的后退速度。
    pub backward_speed: i32,
    /// 全局转向极性:轮子通道与物理左右反接的底盘置 true。
    ///
    /// 一个开关同时翻转所有闭环差的左右方向:追球修正、丢球搜索、追桶趋近、
    /// 找桶旋转(接线反接补偿),让同一种补偿一致生效;正常接线保持 false。
    /// 抓取盲转方向由 `[grab] grab_turn_direction` 单独指定,不随本开关走。
    pub turn_reverse: bool,
    /// 大方位角先原地对准:偏差 ≥ 此像素数(640 宽基准)时,不论远近都用原地转,不边走边修。
    /// 行驶中的差速修正幅值小,追不上大方位角 —— 车会直冲到球的侧旁再卡住。
    pub pivot_offset_px: i32,
    /// 原地转卡死自救的加成上限(cmd 单位):连续几个脉冲都没让偏差变化时逐脉冲 +2。
    pub pivot_stall_boost_max: i32,
    /// 近距无进展看门狗的作用范围:等效距离 z_hat(米)低于它才开始计时。
    pub stuck_watch_z: f32,
    /// 近距无进展看门狗的时限(毫秒):距离与偏差都没改善持续这么久,就后退重追。
    pub stuck_timeout_ms: u64,
    /// 看门狗触发后的后退脉冲时长(毫秒)。
    pub stuck_backoff_ms: u64,
    /// 定点扫描搜索("转一拍、停一拍",找球/找桶共用)每拍原地转的时长(ms,按墙钟计)。
    pub scan_spin_ms: u64,
    /// 每拍之间停稳看画的最短时长(ms;实际不少于两帧,保证取到清晰帧)。
    pub scan_dwell_ms: u64,
    /// 定点扫描每拍的原地转速度。
    pub scan_speed: i32,
    /// 转一圈的拍数(300ms 一拍实测约 27°):方向记忆按它折算每拍转角,满一圈挪车也按它数。
    pub scan_steps_per_turn: i32,
    /// 第15次修改:找桶起手"回到来时的桶",不停看连续转的时长 = (桶的方位 − 它) / 120°/s(封顶见
    /// robot.rs `RETURN_JUMP_MAX_MS`)。留的角度保证连续转加上刹车余转也不会把桶转出画面,剩下
    /// 的交给逐拍扫 —— 宁可停下补一拍,别转过头。
    pub return_jump_lead_deg: f32,
}

impl Default for ChassisConfig {
    fn default() -> Self {
        Self {
            reference_frame_width: REFERENCE_FRAME_WIDTH,
            center_margin: CENTER_MARGIN,
            margin_proximity_gain: MARGIN_PROXIMITY_GAIN,
            lane_break_px: LANE_BREAK_PX,
            turn_pulse_speed: TURN_PULSE_SPEED,
            turn_pulse_speed_diff: TURN_PULSE_SPEED_DIFF,
            turn_pulse_gain_ms: TURN_PULSE_GAIN_MS,
            turn_pulse_min_ms: TURN_PULSE_MIN_MS,
            turn_pulse_max_ms: TURN_PULSE_MAX_MS,
            turn_pulse_min_inplace_ms: TURN_PULSE_MIN_MS,
            near_pulse_min_ms: NEAR_PULSE_MIN_MS,
            near_pulse_max_ms: NEAR_PULSE_MAX_MS,
            correct_settle_ms: CORRECT_SETTLE_MS,
            brake_travel_margin: BRAKE_TRAVEL_MARGIN,
            proximity_damp_min: PROXIMITY_DAMP_MIN,
            turn_inplace_area: TURN_INPLACE_AREA,
            chase_far_area: CHASE_FAR_AREA,
            chase_mid_area: CHASE_MID_AREA,
            chase_speed_far: CHASE_SPEED_FAR,
            chase_speed_mid: CHASE_SPEED_MID,
            chase_speed_near: CHASE_SPEED_NEAR,
            chase_v_max: 0.65,
            chase_brake_decel: 0.38,
            chase_brake_lag_s: 0.20,
            chase_kff_v: 95.0,
            chase_kp_v: 75.0,
            chase_steer_kp: 0.34,
            chase_steer_kd: 0.095,
            chase_steer_max: 30,
            chase_steer_min: 12,
            chase_steer_exit_px: 14,
            chase_dist_scale: crate::chase::DEFAULT_DIST_SCALE_M,
            idle_speed: IDLE_SPEED,
            backward_speed: BACKWARD_SPEED,
            turn_reverse: false,
            pivot_offset_px: PIVOT_OFFSET_PX,
            pivot_stall_boost_max: PIVOT_STALL_BOOST_MAX,
            stuck_watch_z: STUCK_WATCH_Z_M,
            stuck_timeout_ms: STUCK_TIMEOUT_MS,
            stuck_backoff_ms: STUCK_BACKOFF_MS,
            scan_spin_ms: SCAN_SPIN_MS,
            scan_dwell_ms: SCAN_DWELL_MS,
            scan_speed: SCAN_SPEED,
            scan_steps_per_turn: SCAN_STEPS_PER_TURN,
            return_jump_lead_deg: RETURN_JUMP_LEAD_DEG,
        }
    }
}

/// 抓取盲转阶段的转向。机械臂/爪子相对相机的偏心方向随装配而变,不同小车需要
/// 不同的方向,故做成显式的 left/right,而不是跟着底盘接线极性走。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GrabTurnDirection {
    /// 盲转阶段左转(左轮回退、右轮前进)。
    #[default]
    Left,
    /// 盲转阶段右转(左轮前进、右轮回退)。
    Right,
}

/// 抓取状态机各段的阈值与时长。
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(default)]
pub struct GrabConfig {
    /// “够近可抓”的面积阈值。
    pub grab_area: f32,
    /// “太近了、先后退”的面积阈值,须大于 grab_area;相等时每次抓取起手都会
    /// 先退再复判(退到带内才盲转),实际抓取距离由复判而不是盲退时长决定。
    pub grab_area_max: f32,
    /// 抓取前盲转微调的次数(补偿爪子偏心);0 = 不盲转。视觉对准之后车再转 θ,
    /// 爪子就偏离球心约 L·sinθ(实测约 3cm),除非确有装配偏心,否则不应开环转动。
    pub grab_turn_count: i32,
    /// 抓取前盲转微调的速度。
    pub grab_turn_speed: i32,
    /// 抓取前盲转微调的转向:left 左转、right 右转,按爪子相对相机的偏心方向选。
    pub grab_turn_direction: GrabTurnDirection,
    /// 面积比 EMA 系数(0~1):越小越平滑,单帧框抖动不直接碰阈值线。
    pub area_filter_alpha: f32,
    /// “够近”触发线的滞回带宽(占 grab_area 的比例):带内抖动不清驻留计时。
    pub grab_hysteresis_frac: f32,
    /// “够近且居中”须连续保持的驻留时长(毫秒)。用时间不用帧数,
    /// 否则确认窗随帧率跑(旧 grab_confirm_threshold 帧数口径已废弃)。
    pub grab_confirm_ms: u64,
    /// 丢失宽限帧数,超过才判定真丢并开始搜索。
    pub lost_grace_frames: i32,
    /// 太近时后退的时长。
    pub grab_backoff_ms: u64,
    /// 每次盲转微调的时长。
    pub grab_turn_ms: u64,
    /// 两次盲转之间的停稳间隔。
    pub grab_turn_gap_ms: u64,
    /// 爪子闭合后等待伺服到位的时长。
    pub grab_close_ms: u64,
    /// 松开后等待伺服到位的时长。
    pub grab_release_ms: u64,
    /// 爪子归位后回到追球前的等待时长。
    pub grab_home_ms: u64,
    /// 触发抓取时允许的最大车速(米/秒):车还在滑行就不下爪,等它停稳再计驻留。
    /// 滑行中触发的抓取会多滑进 1~4cm,落在"太近"一侧。
    pub grab_fire_max_speed: f32,
    /// 对准列偏移(像素,640 宽基准,正值 = 让球停在画面中心右侧这么多像素)。
    /// 爪子轴线相对相机轴线若有装配偏心,用视觉闭环把球对到爪子的列上,而不是开环盲转。
    pub grab_aim_offset_px: i32,
    /// 下爪瞬间允许的最大横向摆动(像素/帧,640 宽基准;≤ 0 关闭)。车还在原地转着的时候球虽然
    /// 正扫过画面中线,爪子却会跟着车头在闭合的 0.2s 里横扫约 1cm —— 等它摆到头再下爪。
    pub grab_fire_max_swing_px: i32,
    /// 门控进入抓球线的面积比,按"预测滑停点"比:再滑 v·τ + v²/2a 之后车会停在这里。
    /// 加载时夹进 `[grab_area, grab_area_max)`:窗口仍由那两个阈值定义,停车点取窗口内。
    pub grab_stop_area: f32,
    /// 进入抓球线后至少等这么久(车真正停住、面积收敛)再决定抓还是退。
    pub grab_settle_ms: u64,
}

impl Default for GrabConfig {
    fn default() -> Self {
        Self {
            grab_area: GRAB_AREA,
            grab_area_max: GRAB_AREA_MAX,
            grab_turn_count: GRAB_TURN_COUNT,
            grab_turn_speed: GRAB_TURN_SPEED,
            grab_turn_direction: GrabTurnDirection::default(),
            area_filter_alpha: AREA_FILTER_ALPHA,
            grab_hysteresis_frac: GRAB_HYSTERESIS_FRAC,
            grab_confirm_ms: GRAB_CONFIRM_MS,
            lost_grace_frames: LOST_GRACE_FRAMES,
            grab_backoff_ms: GRAB_BACKOFF_MS,
            grab_turn_ms: GRAB_TURN_MS,
            grab_turn_gap_ms: GRAB_TURN_GAP_MS,
            grab_close_ms: GRAB_CLOSE_MS,
            grab_release_ms: GRAB_RELEASE_MS,
            grab_home_ms: GRAB_HOME_MS,
            grab_fire_max_speed: GRAB_FIRE_MAX_SPEED,
            grab_aim_offset_px: GRAB_AIM_OFFSET_PX,
            grab_fire_max_swing_px: GRAB_FIRE_MAX_SWING_PX,
            grab_stop_area: GRAB_STOP_AREA,
            grab_settle_ms: GRAB_SETTLE_MS,
        }
    }
}

/// 找桶阶段的原地旋转方向（`left` 逆时针 / `right` 顺时针）。
///
/// 默认 `right` 以保持与既有测试和旧配置兼容；当初赛红桶固定位于机器人左侧时，
/// 可在配置中设为 `left`，抓完球直接左转对准红桶，不必白转大半圈。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BucketSearchDirection {
    /// 左转搜索（左轮倒、右轮进）。
    Left,
    /// 右转搜索（左轮进、右轮倒）。
    #[default]
    Right,
}

impl BucketSearchDirection {
    /// 轮速符号：左转 `-1`（`drive(-s, s)`），右转 `+1`（`drive(s, -s)`）。
    pub fn motor_sign(self) -> i32 {
        match self {
            Self::Left => -1,
            Self::Right => 1,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Left => "left",
            Self::Right => "right",
        }
    }
}

/// 目标桶色。配置文件里只写颜色名(`bucket_color = "blue"`)。
///
/// 色相窗口、饱和度/亮度下限是实现细节,放在 `bucket.rs` 的预设表里,由本枚举去查表 ——
/// 让使用者去调 H/S/V 只会调坏:窗口得盖住真实的深蓝/浅蓝,还被网球的黄绿挡着。
///
/// 只提供与网球(H 约 55~70)分得开的颜色:黄色正好压在球身上,选了会把手里那颗球当
/// 成桶,所以刻意不提供。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BucketColor {
    /// 蓝色(默认)。
    #[default]
    Blue,
    /// 红色。
    Red,
    /// 绿色。
    Green,
}

/// 追桶/放桶参数:是否追桶、目标颜色、两级趋近速度、中心死区、找桶与放球时序。
///
/// 闭环比追球简单得多(桶是静止大目标),所以这里的值大多沿用参考实现;换颜色、
/// 换桶尺寸都是改这里,不用重编译。
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(default)]
pub struct BucketConfig {
    /// 抓到球后是否进入“追桶 → 放球”循环;false 退回旧行为(抓完原地松爪再追球)。
    pub chase_bucket: bool,
    /// 目标桶色:只写颜色名,色相窗口那种内情不进配置文件。
    pub bucket_color: BucketColor,
    /// 连通域最小面积(全分辨率像素数,色度网格上按采样率折算)。
    pub min_area_fullres: i32,
    /// 连续多少帧看到桶才确认(防抖)。
    pub confirm_frames: i32,
    /// 趋近中连续多少帧看不到桶 → 退回搜索。
    pub lost_frames: i32,
    /// 找不到桶时原地旋转搜索的速度。
    pub search_speed: i32,
    /// 趋近速度(远方一档)。
    pub approach_speed: i32,
    /// 制动区(面积 ≥ area_brake)的蠕行速度。须高于“下单但车不动”的下限,且不高于
    /// approach_speed;加载时会被钳到合法区间(见 bucket.rs 的 `approach_speeds`)。
    pub brake_speed: i32,
    /// 进入制动区的面积比(降到蠕行速度,避免撞桶)。
    pub area_brake: f32,
    /// 够近可放球的面积比。
    pub area_deposit: f32,
    /// 比例转向增益:bias = k_turn × 偏差 / 半宽。
    pub k_turn: f32,
    /// 转向 bias 的上限(单轮加减的最大幅值)。
    pub max_bias: i32,
    /// 中心死区(全分辨率像素),偏差在此内不转。
    pub center_dead_zone: i32,
    /// 放球前的硬刹时长(ms)。
    pub brake_ms: u64,
    /// 连续多少帧达到 `area_deposit` 才触发投桶刹车（防单帧误投，默认 1 保持旧测试兼容）。
    pub deposit_confirm_frames: i32,
    /// 松爪后等舵机走完的时长(ms)。
    pub deposit_ms: u64,
    /// 机械臂归位后、回追球前的等待(ms)。
    pub home_ms: u64,
    /// 放完球后的倒退时长(ms):车头几乎贴着桶,不退就原地旋转会蹭到桶壁。
    /// 只求退开、不求停准,所以按帧推进即可(不是抓球那个跑满墙钟的后退脉冲)。
    /// 0 = 不退。速度沿用 `[chassis] backward_speed`。
    pub deposit_backoff_ms: u64,
    /// 找不到桶时的原地搜索方向：`left`（左转）或 `right`（右转，默认）。
    pub search_direction: BucketSearchDirection,
    /// 放球后是否先倒车离开桶壁再收回机械臂（`true` = 先倒车再收臂，避免贴桶收臂干涉；
    /// `false` = 保持旧顺序先收臂再倒车，默认）。
    pub backoff_before_home: bool,
}

impl Default for BucketConfig {
    fn default() -> Self {
        Self {
            chase_bucket: true,
            bucket_color: BucketColor::default(),
            min_area_fullres: BUCKET_MIN_AREA_FULLRES,
            confirm_frames: BUCKET_CONFIRM_CNT,
            lost_frames: BUCKET_LOST_FRAMES,
            search_speed: BUCKET_SEARCH_SPD,
            approach_speed: BUCKET_APPROACH_SPD,
            brake_speed: BUCKET_BRAKE_SPD,
            area_brake: BUCKET_AREA_BRAKE,
            area_deposit: BUCKET_AREA_DEPOSIT,
            k_turn: BUCKET_K_TURN,
            max_bias: BUCKET_MAX_BIAS,
            center_dead_zone: BUCKET_CENTER_DEAD_ZONE,
            brake_ms: BUCKET_BRAKE_MS,
            deposit_confirm_frames: 1,
            deposit_ms: BUCKET_DEPOSIT_MS,
            home_ms: BUCKET_HOME_MS,
            deposit_backoff_ms: BUCKET_DEPOSIT_BACKOFF_MS,
            search_direction: BucketSearchDirection::default(),
            backoff_before_home: false,
        }
    }
}

/// 机械臂舵机姿势、脉标定与抓取动作时序。
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(default)]
pub struct ArmConfig {
    /// 爪子张开角度(舵机2)。
    pub id2_angle_open: f32,
    /// 爪子闭合角度(舵机2)。
    pub id2_angle_close: f32,
    /// 舵机全量程角度,用于角度→脉宽映射。
    pub angle_max: f32,
    /// 脉宽下限(对应 0°)。
    pub pulse_min: i32,
    /// 脉宽上限(对应 angle_max)。
    pub pulse_max: i32,
    /// 舵机0 待抓/归位角度。
    pub servo0_ready: f32,
    /// 舵机1 待抓/归位角度。
    pub servo1_ready: f32,
    /// 舵机0 伸到最低(抓取)角度。
    pub servo0_grab: f32,
    /// 舵机1 伸到最低(抓取)角度。
    pub servo1_grab: f32,
    /// 舵机0 抬起(持球)角度。
    pub servo0_lift: f32,
    /// 舵机1 抬起(持球)角度。
    pub servo1_lift: f32,
    /// 抓取完成后是否读回夹爪闭合角度,据此判断有没有真的夹到球。
    pub grab_verify: bool,
    /// 空合判定容差(度):读回角度在闭合角以上此值以内仍算"空合"。
    pub grab_close_tolerance_deg: f32,
    /// 每条 set_angle 指令的运动时长(time_ms)。
    pub grab_move_time_ms: i32,
    /// grab() 第 1 步(伸到最低、张爪)后的等待。
    pub grab_settle_pre_close_ms: u64,
    /// grab() 第 2 步(闭爪)后的等待。
    pub grab_settle_close_ms: u64,
    /// grab() 第 3 步(抬起)后的等待。
    pub grab_settle_lift_ms: u64,
}

impl Default for ArmConfig {
    fn default() -> Self {
        Self {
            id2_angle_open: ID2_ANGLE_OPEN,
            id2_angle_close: ID2_ANGLE_CLOSE,
            angle_max: ANGLE_MAX,
            pulse_min: PULSE_MIN,
            pulse_max: PULSE_MAX,
            servo0_ready: SERVO0_READY,
            servo1_ready: SERVO1_READY,
            servo0_grab: SERVO0_GRAB,
            servo1_grab: SERVO1_GRAB,
            servo0_lift: SERVO0_LIFT,
            servo1_lift: SERVO1_LIFT,
            grab_verify: GRAB_VERIFY,
            grab_close_tolerance_deg: GRAB_CLOSE_TOLERANCE_DEG,
            grab_move_time_ms: 1000,
            grab_settle_pre_close_ms: 1500,
            grab_settle_close_ms: 1000,
            grab_settle_lift_ms: 1200,
        }
    }
}

/// 电机映射参数(`MotorConfig` 的可外置子集,`device` 仍走命令行)。
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(default)]
pub struct MotorFileConfig {
    /// PWM 满量程缩放(百分比)。
    pub speed_scale: i32,
    /// 死区映射的速度下限。
    pub min_speed: i32,
    /// 编码器每转脉冲数。
    pub ppr: u16,
    /// PWM 频率。
    pub pwm_freq: u16,
}

impl Default for MotorFileConfig {
    fn default() -> Self {
        let motor = MotorConfig::default();
        Self {
            speed_scale: motor.speed_scale,
            min_speed: motor.min_speed,
            ppr: motor.ppr,
            pwm_freq: motor.pwm_freq,
        }
    }
}

/// 顶层配置:TOML 的五个 section。整份及每个 section 都允许缺省,缺省即回退到
/// 内置默认值。
#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct Config {
    pub chassis: ChassisConfig,
    pub grab: GrabConfig,
    pub arm: ArmConfig,
    pub bucket: BucketConfig,
    pub motor: MotorFileConfig,
}

static CONFIG: OnceLock<Config> = OnceLock::new();

/// 板端默认配置路径,与二进制 `/root/akars` 同目录。
pub const DEFAULT_CONFIG_PATH: &str = "/root/akars.toml";

/// 把加载好的配置装进全局,供各控制函数读取。仅第一次调用生效。
pub fn init(cfg: Config) {
    let _ = CONFIG.set(cfg);
}

/// 读取当前配置;未 [`init`] 时返回默认值(单元测试走这条路径)。
pub fn get() -> Config {
    CONFIG.get().copied().unwrap_or_default()
}

/// 从 `path` 加载 TOML 配置。
///
/// 文件不存在、读取失败或解析失败都不 panic,而是打印提示并回退到 [`Config::default`],
/// 保证程序总能起来。解析成功时,缺省字段由 `#[serde(default)]` 逐项填回默认值。
pub fn load(path: &Path) -> Config {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(err) => {
            if err.kind() == std::io::ErrorKind::NotFound {
                eprintln!(
                    "[config] no config file at {}, using built-in defaults",
                    path.display()
                );
            } else {
                eprintln!(
                    "[config] failed to read {}: {err}; using built-in defaults",
                    path.display()
                );
            }
            return Config::default();
        }
    };

    match toml::from_str::<Config>(&text) {
        Ok(cfg) => {
            eprintln!("[config] loaded {}", path.display());
            cfg
        }
        Err(err) => {
            eprintln!(
                "[config] failed to parse {}: {err}; using built-in defaults",
                path.display()
            );
            Config::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{BucketColor, BucketConfig, Config, GrabTurnDirection, get};

    /// 仓库里的实车配置 `akars.toml` 必须能完整解析并命中关键参数，防止拼写或类型错误上板。
    #[test]
    fn board_akars_toml_parses_cleanly() {
        let cfg: Config = toml::from_str(include_str!("../akars.toml"))
            .expect("akars.toml 解析失败");
        assert_eq!(cfg.bucket.bucket_color, BucketColor::Red);
        assert!(cfg.bucket.chase_bucket);
        assert_eq!(cfg.bucket.search_direction, super::BucketSearchDirection::Left);
        assert!(cfg.bucket.backoff_before_home);
        assert_eq!(cfg.bucket.min_area_fullres, 3500);
        assert_eq!(cfg.bucket.search_speed, 32);
        assert_eq!(cfg.bucket.deposit_confirm_frames, 2);
        assert_eq!(cfg.bucket.deposit_backoff_ms, 1600);
        assert!((cfg.bucket.area_deposit - 0.65).abs() < 1e-3);
        assert_eq!(cfg.grab.grab_turn_direction, GrabTurnDirection::Left);
        assert!((cfg.arm.servo0_grab - 230.0).abs() < 1e-3);
        assert!((cfg.arm.servo1_ready - 20.0).abs() < 1e-3);
        assert_eq!(cfg.motor.speed_scale, 76);
        assert_eq!(cfg.motor.min_speed, 18);
        assert_eq!(cfg.chassis.center_margin, 60);
        assert!((cfg.chassis.margin_proximity_gain - 1.2).abs() < 1e-3);
        assert!((cfg.grab.grab_area - 0.42).abs() < 1e-3);
        assert!((cfg.grab.grab_area_max - 0.52).abs() < 1e-3);
        // 第 12 次修改:抓前不盲转、停稳才下爪、大方位角先对准、死锁看门狗兜底。
        assert_eq!(cfg.grab.grab_turn_count, 0);
        assert!((cfg.grab.grab_fire_max_speed - 0.04).abs() < 1e-6);
        assert_eq!(cfg.grab.grab_aim_offset_px, 0);
        assert_eq!(cfg.chassis.pivot_offset_px, 140);
        assert_eq!(cfg.chassis.stuck_timeout_ms, 5000);
        // 近距原地转脉冲恰好 1 帧;车头还在摆时不下爪。
        assert_eq!(cfg.chassis.turn_pulse_min_inplace_ms, 45);
        assert_eq!(cfg.grab.grab_fire_max_swing_px, 18);
        // 第 14 次修改:近距原地转脉冲按墙钟定时、与偏差成正比;停稳后偏差还大先小转对准再下爪。
        assert_eq!(cfg.chassis.near_pulse_min_ms, 25);
        assert_eq!(cfg.chassis.near_pulse_max_ms, 70);
        // 第 13 次修改:按预测滑停点停车、停稳再决策;定点扫描 + 找桶方向记忆。
        assert!((cfg.grab.grab_stop_area - 0.44).abs() < 1e-6);
        assert_eq!(cfg.grab.grab_settle_ms, 300);
        assert_eq!(cfg.chassis.scan_spin_ms, 300);
        assert_eq!(cfg.chassis.scan_dwell_ms, 280);
        assert_eq!(cfg.chassis.scan_speed, 32);
        assert_eq!(cfg.chassis.scan_steps_per_turn, 13);
        // 第 15 次修改:回到来时的桶(位姿记忆 + 找桶起手连续转)。
        assert_eq!(cfg.chassis.return_jump_lead_deg, 40.0);
        assert_eq!(cfg.grab.grab_home_ms, 750);
        assert_eq!(cfg.grab.grab_turn_speed, 26);
        assert_eq!(cfg.grab.grab_turn_ms, 180);
        assert_eq!(cfg.arm.grab_move_time_ms, 1000);
        assert!((cfg.chassis.chase_v_max - 0.78).abs() < 1e-3);
        assert!((cfg.chassis.chase_brake_decel - 0.28).abs() < 1e-3);
        assert!((cfg.chassis.chase_brake_lag_s - 0.27).abs() < 1e-3);
        assert_eq!(cfg.chassis.lane_break_px, 24);
        assert_eq!(cfg.chassis.turn_pulse_speed, 26);
        assert_eq!(cfg.chassis.turn_pulse_speed_diff, 12);
        assert_eq!(cfg.grab.grab_confirm_ms, 50);
    }

    /// `search_direction` 和 `backoff_before_home` 能正常解析，缺省保持旧行为。
    #[test]
    fn bucket_search_direction_and_backoff_before_home_parse() {
        let def = Config::default().bucket;
        assert_eq!(def.search_direction, super::BucketSearchDirection::Right);
        assert!(!def.backoff_before_home);

        let cfg: Config = toml::from_str(
            "[bucket]\nsearch_direction = \"left\"\nbackoff_before_home = true\n",
        )
        .unwrap();
        assert_eq!(cfg.bucket.search_direction, super::BucketSearchDirection::Left);
        assert!(cfg.bucket.backoff_before_home);
    }

    /// 缺省字段回退到内置默认,给出的字段生效。
    #[test]
    fn partial_override_keeps_defaults() {
        let toml = r#"
[chassis]
turn_pulse_speed = 33
"#;
        // 只给 chassis.turn_pulse_speed,其它 chassis 字段以及 grab/arm/motor 整段都缺省。
        let cfg: Config = toml::from_str(toml).unwrap();
        assert_eq!(cfg.chassis.turn_pulse_speed, 33);
        assert_eq!(
            cfg.chassis.turn_pulse_speed_diff,
            Config::default().chassis.turn_pulse_speed_diff
        );
        assert_eq!(cfg.grab, Config::default().grab);
        assert_eq!(cfg.arm, Config::default().arm);
    }

    /// 未 init 时 get() 走默认值,保证控制函数的单测确定性。
    #[test]
    fn get_returns_default_before_init() {
        assert_eq!(get(), Config::default());
    }

    /// `[bucket]` 段:给出的字段生效,其余逐项回退默认 —— 追桶参数改配置文件即可。
    #[test]
    fn bucket_section_overrides_defaults() {
        let cfg: Config = toml::from_str(
            "[bucket]\nbucket_color = \"red\"\napproach_speed = 30\narea_deposit = 0.85\n",
        )
        .unwrap();
        assert_eq!(cfg.bucket.bucket_color, BucketColor::Red);
        assert_eq!(cfg.bucket.approach_speed, 30);
        assert_eq!(cfg.bucket.area_deposit, 0.85);
        assert_eq!(
            cfg.bucket.search_speed,
            BucketConfig::default().search_speed
        );
        assert_eq!(cfg.bucket.home_ms, BucketConfig::default().home_ms);
    }

    /// 目标色只认颜色名,缺省是蓝。
    #[test]
    fn bucket_colour_parses_and_defaults() {
        assert_eq!(Config::default().bucket.bucket_color, BucketColor::Blue);
        let cfg: Config = toml::from_str("[bucket]\nbucket_color = \"green\"\n").unwrap();
        assert_eq!(cfg.bucket.bucket_color, BucketColor::Green);
    }

    /// 拼错的颜色名会让整份文件解析失败(加载器打印警告后全走默认),而不是静默
    /// 挑一个别的窗口 —— 挑错了车会对着一面墙追很久。
    #[test]
    fn unknown_bucket_colour_is_rejected() {
        assert!(toml::from_str::<Config>("[bucket]\nbucket_color = \"purple\"\n").is_err());
    }

    /// 仓库里的 `akars.example.toml` 必须能整份解析:serde 会静默忽略拼错的键名,
    /// 只有真解析一次才能发现(例如把 min_area_fullres 打成 trl_min_area_fullres)。
    #[test]
    fn example_toml_parses_and_keeps_bucket_values() {
        let cfg: Config = toml::from_str(include_str!("../akars.example.toml"))
            .expect("akars.example.toml 解析失败");
        // 抽几个键确认确实落进了结构体(改示例里的标定值时同步更新这里)。
        assert_eq!(cfg.bucket.bucket_color, BucketColor::Blue);
        assert_eq!(cfg.bucket.min_area_fullres, 1000);
        assert_eq!(cfg.bucket.k_turn, 20.0);
        // 只写部分键的文件仍应保留其它 section 的默认值。
        assert!(cfg.bucket.chase_bucket);
    }

    /// chase_bucket 在 `[bucket]` 段,缺省为开,TOML 显式写 false 才关掉追桶循环。
    #[test]
    fn chase_bucket_parses_and_defaults() {
        assert!(Config::default().bucket.chase_bucket);
        let cfg: Config = toml::from_str("[bucket]\nchase_bucket = false\n").unwrap();
        assert!(!cfg.bucket.chase_bucket);
    }

    /// grab_turn_direction 接受 "left"/"right",缺省回退到 Left。
    #[test]
    fn grab_turn_direction_parses_and_defaults() {
        let cfg: Config = toml::from_str("[grab]\ngrab_turn_direction = \"right\"\n").unwrap();
        assert_eq!(cfg.grab.grab_turn_direction, GrabTurnDirection::Right);
        assert_eq!(
            Config::default().grab.grab_turn_direction,
            GrabTurnDirection::Left
        );
    }
}
