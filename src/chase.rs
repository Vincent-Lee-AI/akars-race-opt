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
    /// 连续低速停滞帧数（`v < 0.012 m/s`），用于区分“真卡静摩擦”与正常减速过渡。
    stall_frames: u8,
    /// 近距破冰脉冲后的观测冷却帧数（跨过 2 帧视觉延迟再决定是否继续加力，防止冲过头顶球）。
    creep_cooldown: u8,
}

impl ChaseController {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        self.dist_obs.reset();
        self.stiction_ff = 0.0;
        self.stall_frames = 0;
        self.creep_cooldown = 0;
    }

    pub fn is_initialized(&self) -> bool {
        self.dist_obs.initialized
    }

    /// 将原始面积比 `area_ratio` 喂入纵向 α-β 观测器。
    pub fn observe(&mut self, raw_area: f32, dt: f32, cfg: &Config) -> ChaseObservation {
        let c_scale = cfg.chassis.chase_dist_scale.max(0.01);
        let safe_area = raw_area.max(0.0005);
        let z_meas = c_scale / safe_area.sqrt();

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
    /// `allow_stiction_creep` 在横向原地转（`turn != 0` 且 `bias = 0`）期间传 `false`，
    /// 防止横向对正期间误把纵向静摩擦积分器顶满导致转完后突然前冲。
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

        let v_ref = if dz > 0.0 {
            let radicand = tau_lag * tau_lag + 2.0 * dz / a_brake;
            (a_brake * (-tau_lag + radicand.sqrt())).clamp(0.0, v_max)
        } else {
            0.0
        };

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
            0.0
        } else {
            // 抗静摩擦破冰 + 跨视觉延迟脉冲观测：
            // 1) 只有连续 2 帧几乎静止（v < 0.012）才判定真卡地板静摩擦（实测 ~18~20% PWM），
            //    彻底移除旧版 u_cap=15.0 锁死，允许破冰前馈升至 24（总输出可达 32 ≈ 26% PWM）；
            // 2) 近距（dz < 3cm）每次发出破冰阶跃后进入 4 帧（~220ms）观测冷却，跨过 2 帧视觉延迟
            //    确认实际位移后再决定是否继续推，既 100% 破除 19% 静摩擦，又绝不冲过头顶球。
            let u_ff = cfg.chassis.chase_kff_v * v_ref;
            let u_pd = cfg.chassis.chase_kp_v * (v_ref - v);
            if !allow_stiction_creep {
                self.stiction_ff = 0.0;
                self.stall_frames = 0;
                self.creep_cooldown = 0;
            } else if self.creep_cooldown > 0 {
                self.creep_cooldown -= 1;
                if v > 0.030 {
                    self.stiction_ff = 0.0;
                    self.stall_frames = 0;
                }
            } else if v < 0.015 && !obs.predicted {
                if dz < 0.03 {
                    // 首次卡顿等 2 帧确认非噪声；冷却结束后若仍卡顿则立即递增下一档破冰脉冲，
                    // 随后冷却 2 帧（= 2 帧视觉延迟）观测真实位移，既快又不冲过头顶球。
                    let already_confirmed = self.stall_frames >= 2;
                    self.stall_frames = self.stall_frames.saturating_add(1);
                    if already_confirmed || self.stall_frames >= 2 {
                        self.stiction_ff = (self.stiction_ff + 4.5).min(24.0);
                        self.creep_cooldown = 2;
                    }
                } else {
                    self.stall_frames = 0;
                    self.stiction_ff = (self.stiction_ff + 3.0).min(22.0);
                }
            } else if v > 0.045 {
                self.stall_frames = 0;
                self.stiction_ff *= 0.40;
                if self.stiction_ff < 0.2 {
                    self.stiction_ff = 0.0;
                }
            } else {
                // 中低速跟走区间（0.015..=0.045 m/s）：车已在正常逼近，近距缓慢收掉破冰前馈，
                // 中远距保留前馈以防高静摩擦地板上刚起步又被拽停。
                if dz < 0.03 {
                    self.stall_frames = 0;
                    self.stiction_ff *= 0.50;
                    if self.stiction_ff < 0.2 {
                        self.stiction_ff = 0.0;
                    }
                }
            }

            let u_cap = if self.creep_cooldown > 0 && dz < 0.03 {
                13.0
            } else if dz < 0.03 {
                u_fwd_max.min(34.0)
            } else {
                u_fwd_max
            };
            (u_ff + u_pd + self.stiction_ff).clamp(0.0, u_cap)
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
mod tests {
    use super::{AlphaBeta1D, ChaseController, Config};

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
                    let eff = pwm.abs() - 4.5;
                    pwm.signum() * (eff * 0.017)
                }
            };

            let vl = wheel_vel(pwm_l);
            let vr = wheel_vel(pwm_r);
            let v_target = 0.5 * (vl + vr);
            let omega_target = (vr - vl) / 0.16;

            if hard_stop || (pwm_l.abs() < 0.1 && pwm_r.abs() < 0.1) {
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

    /// 模拟选项 B 完整组合：纵向 ChaseController + 横向原厂三态 Straight/Correcting/Settling + 原地转卡死自救。
    fn run_option_b_sim(
        cfg: &Config,
        z0: f32,
        y0: f32,
        straight_stiction_pwm: f32,
        spin_stiction_pwm: f32,
        drop_frames: &[u64],
        outlier_frame: Option<u64>,
    ) -> (f32, f32, f32) {
        let mut ctrl = ChaseController::new();
        let mut sim = CarSim {
            speed_scale: cfg.motor.speed_scale,
            min_speed: cfg.motor.min_speed,
            ..CarSim::new(z0, y0, straight_stiction_pwm, spin_stiction_pwm)
        };

        let mut delay_q: Vec<(f32, i32)> = Vec::new();
        let dt = 0.055_f32;
        let mut engaged = false;
        let mut final_time = 0.0;
        let mut prev_offset: Option<i32> = None;
        let mut correct_until_s = 0.0_f32;
        let mut correct_dir = 0i32;
        let mut settle_until_s = 0.0_f32;
        let mut phase = 0u8; // 0=Straight, 1=Correcting, 2=Settling
        let mut turn_stall_frames = 0u8;

        for frame in 0..240u64 {
            let now_s = frame as f32 * dt;
            final_time = now_s;
            let (area_now, cx_now) = sim.sense(cfg.chassis.chase_dist_scale, frame);
            delay_q.push((area_now, cx_now));
            if delay_q.len() < 2 {
                continue;
            }
            let (area_meas, cx_meas) = delay_q.remove(0);

            if drop_frames.contains(&frame) {
                if let Some(obs) = ctrl.predict_miss(dt, cfg) {
                    if obs.z_hat < 0.24 {
                        for _ in 0..5 {
                            sim.step_physics(0, 0, true, dt / 5.0);
                        }
                    } else {
                    let lon = ctrl.step_longitudinal(&obs, engaged, phase == 0, cfg);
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
                continue;
            }

            let (area_use, cx_use) = if outlier_frame == Some(frame) {
                ((area_meas * 8.0).min(0.88), cx_meas)
            } else {
                (area_meas, cx_meas)
            };

            let obs = ctrl.observe(area_use, dt, cfg);
            let band = cfg.grab.grab_area * cfg.grab.grab_hysteresis_frac;
            if engaged {
                if obs.area_ema < cfg.grab.grab_area - band {
                    engaged = false;
                }
            } else if obs.area_ema >= cfg.grab.grab_area {
                engaged = true;
            }

            let phase_allows_creep = phase == 0;
            let lon = ctrl.step_longitudinal(&obs, engaged, phase_allows_creep, cfg);
            let offset = cx_use - 320;
            let centered = offset.abs() <= cfg.chassis.center_margin;

            let (l, r, hs) = if engaged && centered {
                (0, 0, true)
            } else {
                // 原厂三态横向转向 + 原地转静摩擦卡死自救
                let turn = match phase {
                    0 => {
                        if offset.abs() > cfg.chassis.lane_break_px {
                            let half_w = 320.0_f32;
                            let norm = (offset.abs() as f32 / half_w).min(1.0);
                            let damp = (1.0 - obs.area_ema.max(0.0))
                                .clamp(cfg.chassis.proximity_damp_min, 1.0);
                            let pulse_s = (cfg.chassis.turn_pulse_gain_ms as f32 * norm * damp)
                                .clamp(
                                    cfg.chassis.turn_pulse_min_ms as f32,
                                    cfg.chassis.turn_pulse_max_ms as f32,
                                )
                                / 1000.0;
                            correct_until_s = now_s + pulse_s;
                            correct_dir = offset.signum();
                            phase = 1;
                            turn_stall_frames = 0;
                        }
                        0
                    }
                    1 => {
                        let moved = prev_offset
                            .map(|p| (p.abs() - offset.abs()).abs())
                            .unwrap_or(0);
                        let inplace = engaged || obs.area_ema >= cfg.chassis.turn_inplace_area;
                        if inplace {
                            if moved < 12 {
                                turn_stall_frames = turn_stall_frames.saturating_add(2).min(12);
                            } else {
                                turn_stall_frames = turn_stall_frames.saturating_sub(1);
                            }
                        }
                        let braked = prev_offset
                            .map(|p| {
                                let travel = (p.abs() - offset.abs()) as f32;
                                travel > 0.0
                                    && (offset.abs() as f32)
                                        <= travel * cfg.chassis.brake_travel_margin
                            })
                            .unwrap_or(false);
                        let flipped = prev_offset
                            .map(|p| p != 0 && offset != 0 && p.signum() != offset.signum())
                            .unwrap_or(false);
                        let dir = correct_dir;
                        if braked || flipped || now_s >= correct_until_s {
                            settle_until_s = now_s + cfg.chassis.correct_settle_ms as f32 / 1000.0;
                            phase = 2;
                            turn_stall_frames = 0;
                            0
                        } else if inplace {
                            let boost = ((turn_stall_frames / 2) as i32 * 2).min(8);
                            dir * (cfg.chassis.turn_pulse_speed + boost).min(38)
                        } else {
                            dir * cfg.chassis.turn_pulse_speed_diff
                        }
                    }
                    _ => {
                        if now_s >= settle_until_s {
                            phase = 0;
                        }
                        0
                    }
                };

                if turn == 0 {
                    if lon.hard_stop || lon.forward_cmd == 0 {
                        (0, 0, true)
                    } else {
                        (lon.forward_cmd, lon.forward_cmd, false)
                    }
                } else {
                    let bias = if engaged || obs.area_ema >= cfg.chassis.turn_inplace_area {
                        0
                    } else {
                        lon.forward_cmd
                    };
                    (bias + turn, bias - turn, false)
                }
            };

            prev_offset = Some(offset);
            for _ in 0..5 {
                sim.step_physics(l, r, hs, dt / 5.0);
            }

            if engaged && centered && sim.v.abs() < 0.015 && frame > 25 {
                break;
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
        assert!(t < 4.5, "1m 闭环追球耗时应明显缩短: t={t:.2}s");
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
            t_far < 5.0,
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
}
