//! 追球双轴闭环控制模块：α-β 状态观测器 + 纵向平方根制动 PD + 横向微分阻尼 PD。
//!
//! 设计针对这台车的四个实测物理特性（来自 `log-crawl1.txt`）：
//! 1. 采样率 ~18 FPS（T_s ≈ 55ms）+ 约 1~2 帧视觉纯滞后；
//! 2. 底盘执行器锁存 + 约 200~300ms 刹车滑行惯性；
//! 3. 低 PWM 静摩擦死区（约 11% 以下轮子不转，突破后突然前窜）；
//! 4. 相机面积量测高度非线性（area ∝ 1/z²，近处灵敏度放大约 70 倍）。
//!
//! 控制律核心：
//! - 在物理等效距离空间 `z = C / sqrt(area)` 做 α-β 滤波（稳态卡尔曼滤波），同时输出平滑
//!   距离 `z_hat`、接近速度 `v_hat`、横向偏差 `ex_hat`、横向速度 `vx_hat`；
// - 新息门限（Huber 软限幅 + 连续 2 帧恢复）抑制 YOLO 单帧野值跳变；
//! - 1~3 帧短漏检用观测器预测保持，绝不清空 `GrabGate` 造成近距重加速猛冲；
//! - 纵向采用恒减速度平方根制动曲线 `v_ref(dz)` + 速度 PD 闭环 + 预测刹车距离提前收油 + 抗静摩擦缓爬；
//! - 横向采用施密特死区 + 连续 PD 微分阻尼 + 饱和保差速混合，彻底消除 `area=0.20` 处的硬阶跃跳变。

use crate::config::Config;

/// 相机距离换算常数：`z = C / sqrt(area)`（单位：米）。
///
/// 标定自本车实测：`grab_area = 0.39` 对应理想抓球点约 `0.115m`，
/// `C = 0.115 * sqrt(0.39) ≈ 0.072m`。
pub const DEFAULT_DIST_SCALE_M: f32 = 0.072;

/// 纵向等效距离观测的野值门限下限（米）。单帧跳变超过此值判定为疑似野值。
const DIST_OUTLIER_GATE_M: f32 = 0.12;
/// 横向偏差观测的野值门限下限（像素，640 宽基准）。
const LAT_OUTLIER_GATE_PX: f32 = 140.0;
/// 连续多少帧偏离预测后强制接受新位置（防止球被碰飞后锁死在旧位置）。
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
    pub fn update(
        &mut self,
        meas: f32,
        dt: f32,
        alpha: f32,
        beta: f32,
        gate_base: f32,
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
        // 允许的物理单帧步长随当前速度略放宽，避免高速行驶时误杀真实位移。
        let gate = gate_base.max(0.35 * self.vel.abs() * dt + gate_base * 0.65);

        if residual.abs() > gate && self.outlier_streak < OUTLIER_RECOVER_STREAK {
            // 疑似单帧野值：位置仅轻度拉回，不污染速度估计。
            self.outlier_streak += 1;
            self.pos = pos_pred + 0.15 * alpha * residual;
            self.vel = (self.vel * 0.9).clamp(-vel_limit, vel_limit);
            return (self.pos, self.vel, true);
        }

        let recovering = self.outlier_streak >= OUTLIER_RECOVER_STREAK;
        self.outlier_streak = 0;
        let alpha = alpha.clamp(0.05, 1.0);
        let beta = beta.clamp(0.0, 0.5);
        if recovering {
            // 连续 2 帧一致落在新位置：确认目标真实跃变，快速拉齐位置并限幅估速。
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
    pub fn predict_miss(&mut self, dt: f32, vel_decay: f32, min_pos: Option<f32>) -> Option<(f32, f32)> {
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

/// 单帧观测器输出（物理单位，直接供控制器与黑匣子日志使用）。
#[derive(Clone, Copy, Debug, Default)]
pub struct ChaseObservation {
    /// 滤波后的等效物理距离（米）。
    pub z_hat: f32,
    /// 径向接近速度（米/秒，正值 = 正在靠近球）。
    pub closing_speed: f32,
    /// 由 `z_hat` 反算的滤波面积比（与 `GrabGate` 统一口径）。
    pub area_ema: f32,
    /// 滤波后的水平偏差（像素，按 640 宽基准缩放，`<0` 偏左，`>0` 偏右）。
    pub ex_hat: f32,
    /// 滤波后的水平变化速度（像素/秒，640 宽基准）。
    pub vx_hat: f32,
    /// 本帧量测是否被野值门限抑制。
    pub outlier_suppressed: bool,
    /// 是否来自短漏检预测（本帧未检出球）。
    pub predicted: bool,
}

/// 双轴 PD 闭环输出的底盘指令。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ChaseCommand {
    /// 左轮归一化指令（-100..=100，喂给 `Motor::drive`）。
    pub left_cmd: i32,
    /// 右轮归一化指令（-100..=100）。
    pub right_cmd: i32,
    /// 纵向已到位或预测即将滑停到位，要求硬刹停。
    pub hard_stop: bool,
    /// 横向 PD 转向是否处于激活态（用于黑匣子日志诊断）。
    pub steering_active: bool,
    /// 纵向静摩擦缓爬前馈是否激活（用于诊断是否卡死）。
    pub stiction_boost: i32,
}

/// 追球双轴闭环控制器状态（保持 `Copy` 以嵌入 `RobotState`）。
#[derive(Clone, Copy, Debug)]
pub struct ChaseController {
    dist_obs: AlphaBeta1D,
    lat_obs: AlphaBeta1D,
    /// 施密特转向滞回锁存：进入需超过 `lane_break_px`，退出需进入 `chase_steer_exit_px`。
    steering_active: bool,
    /// 纵向抗静摩擦缓爬前馈（cmd 单位，0..=18）。
    stiction_ff: f32,
}

impl Default for ChaseController {
    fn default() -> Self {
        Self::new()
    }
}

impl ChaseController {
    pub fn new() -> Self {
        Self {
            dist_obs: AlphaBeta1D::default(),
            lat_obs: AlphaBeta1D::default(),
            steering_active: false,
            stiction_ff: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.dist_obs.reset();
        self.lat_obs.reset();
        self.steering_active = false;
        self.stiction_ff = 0.0;
    }

    pub fn is_initialized(&self) -> bool {
        self.dist_obs.initialized
    }

    /// 将原始检测 `(area_ratio, ball_cx)` 喂入 α-β 观测器。
    pub fn observe(
        &mut self,
        raw_area: f32,
        ball_cx: i32,
        image_w: i32,
        dt: f32,
        cfg: &Config,
    ) -> ChaseObservation {
        let c_scale = cfg.chassis.chase_dist_scale.max(0.01);
        let safe_area = raw_area.max(0.0005);
        let z_meas = c_scale / safe_area.sqrt();

        let ref_w = cfg.chassis.reference_frame_width.max(1.0);
        let w_scale = ref_w / (image_w.max(1) as f32);
        let ex_meas = (ball_cx as f32 - (image_w as f32) * 0.5) * w_scale;

        // 纵向距离：稍平滑（alpha=0.55, beta=0.12）以得到干净的接近速度 vz 供刹车闭环使用。
        let (z_hat, vz, z_outlier) = self.dist_obs.update(
            z_meas,
            dt,
            0.55,
            0.12,
            DIST_OUTLIER_GATE_M,
            1.2,
        );
        // 横向偏差：稍灵敏（alpha=0.65, beta=0.16）以提供及时微分阻尼防摆头。
        let (ex_hat, vx_hat, x_outlier) = self.lat_obs.update(
            ex_meas,
            dt,
            0.65,
            0.16,
            LAT_OUTLIER_GATE_PX,
            800.0,
        );

        let z_pos = z_hat.max(0.03);
        let area_ema = ((c_scale / z_pos).powi(2)).clamp(0.0, 1.0);

        ChaseObservation {
            z_hat: z_pos,
            closing_speed: -vz,
            area_ema,
            ex_hat,
            vx_hat,
            outlier_suppressed: z_outlier || x_outlier,
            predicted: false,
        }
    }

    /// 短漏检（1~3 帧）预测保持：不重置滤波器，温和衰减速度。
    pub fn predict_miss(&mut self, dt: f32, cfg: &Config) -> Option<ChaseObservation> {
        let c_scale = cfg.chassis.chase_dist_scale.max(0.01);
        let (z_hat, vz) = self.dist_obs.predict_miss(dt, 0.55, Some(0.03))?;
        let (ex_hat, vx_hat) = self.lat_obs.predict_miss(dt, 0.55, None)?;
        let z_pos = z_hat.max(0.03);
        let area_ema = ((c_scale / z_pos).powi(2)).clamp(0.0, 1.0);

        Some(ChaseObservation {
            z_hat: z_pos,
            closing_speed: -vz,
            area_ema,
            ex_hat,
            vx_hat,
            outlier_suppressed: false,
            predicted: true,
        })
    }

    /// 运行一次双轴 PD 闭环控制律，输出左右轮目标指令。
    ///
    /// `polarity`: 全局转向极性（`turn_reverse = false` 时为 `+1`，`true` 时为 `-1`）。
    pub fn step(
        &mut self,
        obs: &ChaseObservation,
        image_w: i32,
        engaged: bool,
        polarity: i32,
        cfg: &Config,
    ) -> ChaseCommand {
        let c_scale = cfg.chassis.chase_dist_scale.max(0.01);
        let z_grab = c_scale / cfg.grab.grab_area.max(0.05).sqrt();
        let dz = obs.z_hat - z_grab;
        let v = obs.closing_speed;

        // ── 1. 纵向：恒减速度平方根制动曲线 + PD 速度闭环 + 预测刹车距离提前收油 ──
        let a_brake = cfg.chassis.chase_brake_decel.max(0.10);
        let tau_lag = cfg.chassis.chase_brake_lag_s.max(0.0);
        let v_max = cfg.chassis.chase_v_max.max(0.15);

        let v_ref = if dz > 0.0 {
            let radicand = tau_lag * tau_lag + 2.0 * dz / a_brake;
            (a_brake * (-tau_lag + radicand.sqrt())).clamp(0.0, v_max)
        } else {
            0.0
        };

        // 按当前实际速度预测滑停终点：若现有动量已足够滑入抓球点（留 6mm 余量），立即收油刹停。
        let v_pos = v.max(0.0);
        let stop_dist = v_pos * tau_lag + (v_pos * v_pos) / (2.0 * a_brake);
        let z_stop = obs.z_hat - stop_dist;
        let coast_will_land = dz > 0.0 && z_stop <= z_grab + 0.006 && v_pos > 0.025;

        let u_fwd_max = (cfg.chassis.chase_speed_far as f32).max(60.0);
        let u_fwd = if engaged || dz <= 0.0 || coast_will_land {
            self.stiction_ff = 0.0;
            0.0
        } else {
            // 抗静摩擦缓爬：距抓球点还远（>2.0cm）且车几乎停住时，温和爬坡前馈；
            // 一旦突破静摩擦开始移动，立即快速衰减，杜绝粘滑猛冲。
            if dz > 0.020 && v < 0.025 && !obs.predicted {
                self.stiction_ff = (self.stiction_ff + 0.90).min(20.0);
            } else if v > 0.045 || dz <= 0.020 {
                self.stiction_ff *= 0.45;
                if self.stiction_ff < 0.2 {
                    self.stiction_ff = 0.0;
                }
            }

            // 纯比例速度前馈 + 速度误差 PD：v_ref -> 0 时指令平滑归零，绝不带底噪冲向球。
            let u_ff = cfg.chassis.chase_kff_v * v_ref;
            let u_pd = cfg.chassis.chase_kp_v * (v_ref - v);
            (u_ff + u_pd + self.stiction_ff).clamp(0.0, u_fwd_max)
        };

        // ── 2. 横向：施密特死区 + 连续 PD 微分阻尼 ──
        let ref_w = cfg.chassis.reference_frame_width.max(1.0);
        let w_scale = ref_w / (image_w.max(1) as f32);
        let enter_px = (cfg.chassis.lane_break_px as f32 * w_scale).max(5.0);
        let exit_px = (cfg.chassis.chase_steer_exit_px as f32 * w_scale).clamp(2.0, enter_px * 0.8);

        if !self.steering_active {
            if obs.ex_hat.abs() > enter_px {
                self.steering_active = true;
            }
        } else if obs.ex_hat.abs() < exit_px && obs.vx_hat.abs() < 55.0 {
            self.steering_active = false;
        }

        let steer_max = cfg.chassis.chase_steer_max.max(10) as f32;
        let steer_min = (cfg.chassis.chase_steer_min as f32).clamp(0.0, steer_max);

        let omega = if self.steering_active {
            // 前瞻 120ms 的预测横向偏差：若当前角速度已经把球带回中心死区或越过中线，
            // 立即撤掉转向力矩靠角动量自然滑停到中心，绝不在中线附近施加反向猛转。
            let ex_pred = obs.ex_hat + obs.vx_hat * 0.12;
            let will_reach_center = ex_pred.abs() <= exit_px
                || (obs.ex_hat != 0.0 && ex_pred != 0.0 && obs.ex_hat.signum() != ex_pred.signum());
            if will_reach_center {
                self.steering_active = false;
                0.0
            } else {
                // 距离自适应阻尼：球越近（dz 越小），像素角灵敏度越高，按 sqrt(z/0.35) 平滑降增益防近距甩过头。
                let prox_atten = (obs.z_hat / 0.35).clamp(0.35, 1.0).sqrt();
                let raw = (cfg.chassis.chase_steer_kp * obs.ex_hat
                    - cfg.chassis.chase_steer_kd * obs.vx_hat)
                    * prox_atten;
                let clamped = raw.clamp(-steer_max, steer_max);
                let mag = clamped.abs().max(steer_min);
                let sign = if clamped != 0.0 {
                    clamped.signum()
                } else {
                    obs.ex_hat.signum()
                };
                sign * mag * (polarity as f32)
            }
        } else {
            0.0
        };

        // ── 3. 平滑纵横耦合 + 饱和保差速分配 ──
        // 彻底取消 turn_inplace_area 处的硬跳变：近处转向越强，前进分量按连续比例平滑衰减。
        let fwd_eff = if engaged || u_fwd <= 0.0 {
            0.0
        } else if omega != 0.0 {
            let prox = (1.0 - (dz / 0.16).clamp(0.0, 1.0)).clamp(0.0, 1.0);
            let turn_frac = (omega.abs() / steer_max.max(1.0)).clamp(0.0, 1.0);
            u_fwd * (1.0 - 0.70 * prox * turn_frac)
        } else {
            u_fwd
        };

        let (left_cmd, right_cmd) = mix_wheels(fwd_eff, omega);
        let hard_stop = engaged || (u_fwd <= 0.5 && left_cmd == 0 && right_cmd == 0);

        ChaseCommand {
            left_cmd,
            right_cmd,
            hard_stop,
            steering_active: self.steering_active,
            stiction_boost: self.stiction_ff.round() as i32,
        }
    }
}

/// 合成左右轮指令并保持饱和时的差速比例（避免单轮顶满 100 导致转向角速度失真）。
fn mix_wheels(fwd: f32, omega: f32) -> (i32, i32) {
    let mut l = fwd + omega;
    let mut r = fwd - omega;
    let peak = l.abs().max(r.abs());
    if peak > 100.0 {
        let scale = 100.0 / peak;
        l *= scale;
        r *= scale;
    }
    (l.round() as i32, r.round() as i32)
}

#[cfg(test)]
mod tests {
    use super::{AlphaBeta1D, ChaseController, Config};

    /// 离散物理底盘仿真器：复现本车实测的
    /// 1) 电机死区映射 (map_deadzone + to_pwm)
    /// 2) 静摩擦死区 (PWM < 11% 轮子不动)
    /// 3) 一阶加速与 220ms 断电滑行惯性
    /// 4) 2 帧 (~110ms) 视觉缓冲队列延迟
    /// 5) 透视相机投影 (area = C^2 / z^2, cx = 320 + fx * theta_err)
    struct CarSim {
        z: f32,           // 车头相机距球前向距离 (m)
        y_lat: f32,       // 球相对车体横向偏移 (m, >0 在右)
        v: f32,           // 当前前向速度 (m/s)
        omega: f32,       // 当前角速度 (rad/s)
        speed_scale: i32,
        min_speed: i32,
        plant_gain: f32,  // 1.0 = 标称底盘，1.4 = 满电快车
        stiction_pwm: f32,
    }

    impl CarSim {
        fn new(z: f32, y_lat: f32, plant_gain: f32, stiction_pwm: f32) -> Self {
            Self {
                z,
                y_lat,
                v: 0.0,
                omega: 0.0,
                speed_scale: 60,
                min_speed: 18,
                plant_gain,
                stiction_pwm,
            }
        }

        fn map_pwm(&self, cmd: i32) -> f32 {
            if cmd == 0 {
                return 0.0;
            }
            let sign = cmd.signum() as f32;
            let mag = cmd.abs().min(100) as f32;
            let mapped = self.min_speed as f32 + (mag - 1.0) * (100.0 - self.min_speed as f32) / 99.0;
            sign * mapped.min(100.0) * (self.speed_scale as f32) / 100.0
        }

        /// 推进一小步物理积分（dt_s 秒），`hard_stop=true` 时应用 ESP32 刹车减速度。
        fn step_physics(&mut self, left_cmd: i32, right_cmd: i32, hard_stop: bool, dt_s: f32) {
            let pwm_l = self.map_pwm(left_cmd);
            let pwm_r = self.map_pwm(right_cmd);

            let wheel_vel = |pwm: f32| -> f32 {
                if pwm.abs() < self.stiction_pwm {
                    0.0
                } else {
                    // 标定自 log-crawl1.txt: PWM 17.5% -> 0.225 m/s, PWM 35% -> 0.50 m/s
                    let eff = pwm.abs() - 4.5;
                    pwm.signum() * (eff * 0.017) * self.plant_gain
                }
            };

            let vl = wheel_vel(pwm_l);
            let vr = wheel_vel(pwm_r);
            let v_target = 0.5 * (vl + vr);
            let omega_target = (vr - vl) / 0.16; // 轮距约 16cm

            if hard_stop || pwm_l.abs() < 0.1 && pwm_r.abs() < 0.1 {
                // 实测约 220ms 滑行惯性 -> 时间常数约 0.14s（主动刹车稍快于自由滑行）
                let tau = if hard_stop { 0.12 } else { 0.18 };
                let decay = (-dt_s / tau).exp();
                self.v *= decay;
                self.omega *= decay;
            } else {
                let tau = 0.11;
                let alpha = 1.0 - (-dt_s / tau).exp();
                self.v += (v_target - self.v) * alpha;
                self.omega += (omega_target - self.omega) * alpha;
            }

            self.z -= self.v * dt_s;
            self.y_lat += self.v * self.omega * dt_s * 0.35;
        }

        /// 相机量测（含确定性伪随机抖动，模拟真实 YOLO 框噪声）。
        fn sense(&self, c_scale: f32, frame: u64, noise: bool) -> (f32, i32) {
            let z_true = self.z.max(0.04);
            let area_true = (c_scale / z_true).powi(2);
            let jitter_a = if noise {
                ((frame as f32 * 1.73).sin()) * 0.025 * area_true
            } else {
                0.0
            };
            let area = (area_true + jitter_a).max(0.0005);

            let angle = self.y_lat.atan2(z_true);
            let cx_true = 320.0 + 520.0 * angle;
            let jitter_x = if noise {
                ((frame as f32 * 2.41).cos()) * 3.5
            } else {
                0.0
            };
            let cx = (cx_true + jitter_x).clamp(10.0, 630.0) as i32;
            (area, cx)
        }
    }

    fn test_config() -> Config {
        let mut cfg = Config::default();
        cfg.motor.speed_scale = 60;
        cfg.motor.min_speed = 18;
        cfg.grab.grab_area = 0.39;
        cfg.grab.grab_area_max = 0.46;
        cfg.chassis.lane_break_px = 30;
        cfg.chassis.chase_speed_far = 70;
        cfg.chassis.chase_speed_near = 24;
        cfg.chassis.chase_v_max = 0.65;
        cfg.chassis.chase_brake_decel = 0.38;
        cfg.chassis.chase_brake_lag_s = 0.20;
        cfg.chassis.chase_kff_v = 95.0;
        cfg.chassis.chase_kp_v = 75.0;
        cfg.chassis.chase_steer_kp = 0.34;
        cfg.chassis.chase_steer_kd = 0.095;
        cfg.chassis.chase_steer_max = 30;
        cfg.chassis.chase_steer_min = 12;
        cfg.chassis.chase_steer_exit_px = 14;
        cfg.chassis.chase_dist_scale = 0.072;
        cfg
    }

    fn run_sim(
        z0: f32,
        y0: f32,
        plant_gain: f32,
        stiction_pwm: f32,
        drop_frames: &[u64],
        outlier_frame: Option<u64>,
    ) -> (f32, f32, f32, f32) {
        let cfg = test_config();
        let mut ctrl = ChaseController::new();
        let mut sim = CarSim::new(z0, y0, plant_gain, stiction_pwm);

        // 2 帧视觉缓冲队列延迟
        let mut delay_q: Vec<(f32, i32)> = Vec::new();
        let dt = 0.055_f32;
        let mut engaged = false;
        let mut final_time = 0.0;
        let mut max_l_cmd_step_near = 0i32;
        let mut prev_l = 0i32;

        for frame in 0..160u64 {
            final_time = frame as f32 * dt;
            let (area_now, cx_now) = sim.sense(cfg.chassis.chase_dist_scale, frame, true);
            delay_q.push((area_now, cx_now));
            if delay_q.len() < 2 {
                continue;
            }
            let (area_meas, cx_meas) = delay_q.remove(0);

            if drop_frames.contains(&frame) {
                let _ = ctrl.predict_miss(dt, &cfg);
                continue;
            }

            let (area_use, cx_use) = if outlier_frame == Some(frame) {
                // 模拟 log-crawl1.txt:276->278 单帧面积跳变 10 倍野值
                ((area_meas * 10.0).min(0.90), cx_meas)
            } else {
                (area_meas, cx_meas)
            };

            let obs = ctrl.observe(area_use, cx_use, 640, dt, &cfg);
            let band = cfg.grab.grab_area * cfg.grab.grab_hysteresis_frac;
            if engaged {
                if obs.area_ema < cfg.grab.grab_area - band {
                    engaged = false;
                }
            } else if obs.area_ema >= cfg.grab.grab_area {
                engaged = true;
            }

            let cmd = ctrl.step(&obs, 640, engaged, 1, &cfg);
            if sim.z < 0.22 && !cmd.steering_active {
                max_l_cmd_step_near = max_l_cmd_step_near.max((cmd.left_cmd - prev_l).abs());
            }
            prev_l = cmd.left_cmd;

            // 物理步进拆成 5 个子步更贴近连续动力学
            for _ in 0..5 {
                sim.step_physics(cmd.left_cmd, cmd.right_cmd, cmd.hard_stop, dt / 5.0);
            }

            // 停稳并进入抓球带即结束仿真
            if engaged && sim.v.abs() < 0.015 && frame > 20 {
                break;
            }
        }

        let final_area = (cfg.chassis.chase_dist_scale / sim.z.max(0.03)).powi(2);
        (sim.z, sim.y_lat, final_area, final_time)
    }

    #[test]
    fn closed_loop_1m_straight_lands_in_grab_window_without_pushing_ball() {
        let (z, y, area, t) = run_sim(1.00, 0.0, 1.0, 10.5, &[], None);
        assert!(
            (0.095..=0.122).contains(&z),
            "1m 直线追球应稳定停在抓球点 (~11.5cm)，不能顶球过冲: z={z:.3}m area={area:.3} t={t:.2}s"
        );
        assert!(y.abs() < 0.03, "直线追球不应明显跑偏: y={y:.3}m");
        assert!(t < 4.0, "1m 闭环追球应显著快于旧版: t={t:.2}s");
    }

    #[test]
    fn closed_loop_recovers_large_lateral_offset_smoothly() {
        let (z, y, area, t) = run_sim(1.00, 0.25, 1.0, 10.5, &[], None);
        assert!(
            (0.095..=0.122).contains(&z),
            "大偏置追球应稳停在抓球窗口内: z={z:.3}m area={area:.3} t={t:.2}s"
        );
        assert!(
            y.abs() < 0.025,
            "到达抓球点时球应已居中（|y| < 2.5cm，约 <35px）: y={y:.3}m"
        );
    }

    #[test]
    fn closed_loop_handles_short_dropouts_without_surge() {
        // 在中近距（第 35~37 帧）连续丢 3 帧 YOLO 检测，不应重置猛冲顶球
        let (z, _y, area, _t) = run_sim(1.00, 0.05, 1.0, 10.5, &[35, 36, 37], None);
        assert!(
            (0.095..=0.122).contains(&z),
            "短漏检 3 帧后仍应稳停在抓球窗口，不能猛冲顶球: z={z:.3}m area={area:.3}"
        );
    }

    #[test]
    fn closed_loop_rejects_single_frame_outlier_jump() {
        // 模拟 log-crawl1.txt:276->278 单帧面积跳变 10 倍野值
        let (z, _y, area, _t) = run_sim(1.00, 0.0, 1.0, 10.5, &[], Some(20));
        assert!(
            (0.095..=0.122).contains(&z),
            "单帧野值应被新息门限抑制，不能误触发提前刹停或猛冲: z={z:.3}m area={area:.3}"
        );
    }

    #[test]
    fn closed_loop_handles_high_static_friction_and_fast_battery() {
        // 高静摩擦（13% PWM）+ 满电快车（1.35 倍增益）双重严苛工况
        let (z, _y, area, t) = run_sim(1.00, 0.08, 1.35, 13.0, &[], None);
        assert!(
            (0.092..=0.124).contains(&z),
            "高静摩擦+快车工况仍不能撞飞球: z={z:.3}m area={area:.3} t={t:.2}s"
        );
    }

    #[test]
    fn alpha_beta_recovers_after_two_consistent_frames_following_step_change() {
        let mut f = AlphaBeta1D::default();
        f.update(1.0, 0.055, 0.55, 0.12, 0.12, 1.2);
        // 单帧大野值被抑制
        let (_, _, suppressed) = f.update(0.2, 0.055, 0.55, 0.12, 0.12, 1.2);
        assert!(suppressed);
        // 连续两帧真实新位置后快速收敛
        f.update(0.2, 0.055, 0.55, 0.12, 0.12, 1.2);
        let (p, _, suppressed3) = f.update(0.2, 0.055, 0.55, 0.12, 0.12, 1.2);
        assert!(!suppressed3);
        assert!((p - 0.2).abs() < 0.15);
    }

    #[test]
    fn board_akars_toml_passes_closed_loop_physics_sim() {
        let cfg: Config =
            toml::from_str(include_str!("../akars.toml")).expect("akars.toml 应能解析");
        for y0 in [0.0_f32, 0.15, -0.15, 0.25, -0.25] {
            let mut ctrl = ChaseController::new();
            let mut sim = CarSim {
                speed_scale: cfg.motor.speed_scale,
                min_speed: cfg.motor.min_speed,
                ..CarSim::new(1.00, y0, 1.0, 10.5)
            };
            let mut delay_q: Vec<(f32, i32)> = Vec::new();
            let dt = 0.055_f32;
            let mut engaged = false;
            let mut final_time = 0.0;

            for frame in 0..180u64 {
                final_time = frame as f32 * dt;
                let (area_now, cx_now) = sim.sense(cfg.chassis.chase_dist_scale, frame, true);
                delay_q.push((area_now, cx_now));
                if delay_q.len() < 2 {
                    continue;
                }
                let (area_meas, cx_meas) = delay_q.remove(0);
                let obs = ctrl.observe(area_meas, cx_meas, 640, dt, &cfg);
                let band = cfg.grab.grab_area * cfg.grab.grab_hysteresis_frac;
                if engaged {
                    if obs.area_ema < cfg.grab.grab_area - band {
                        engaged = false;
                    }
                } else if obs.area_ema >= cfg.grab.grab_area {
                    engaged = true;
                }
                let cmd = ctrl.step(&obs, 640, engaged, 1, &cfg);
                for _ in 0..5 {
                    sim.step_physics(cmd.left_cmd, cmd.right_cmd, cmd.hard_stop, dt / 5.0);
                }
                if engaged && sim.v.abs() < 0.015 && frame > 20 {
                    break;
                }
            }
            let final_area = (cfg.chassis.chase_dist_scale / sim.z.max(0.03)).powi(2);
            assert!(
                (0.095..=0.124).contains(&sim.z),
                "实车 akars.toml (y0={y0}) 应稳停在抓球窗口内: z={:.3}m y={:.3}m area={:.3} t={:.2}s",
                sim.z,
                sim.y_lat,
                final_area,
                final_time
            );
            assert!(
                sim.y_lat.abs() < 0.025,
                "实车 akars.toml (y0={y0}) 应无超调居中（|y|<2.5cm）: y={:.3}m t={:.2}s",
                sim.y_lat,
                final_time
            );
        }
    }
}
