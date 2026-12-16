use akars::arm::Arm;
use akars::camera::UsbCamera;
use akars::config::{self, DEFAULT_CONFIG_PATH};
use akars::motor::{Motor, MotorConfig};
use akars::robot::{
    RobotConfig, boot_elapsed_ms, boot_stage_log, boot_stage_log_buffered,
    install_signal_handlers, run_tennis_hunter_with_boot_pulses,
};
use akars::tpu::{InferenceConfig, open_model};
use akars::web::{WebConfig, serve};
use std::env;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Debug)]
struct Cli {
    model: PathBuf,
    camera: String,
    motor: String,
    arm: String,
    frames: Option<u64>,
    classes: i32,
    conf: f32,
    iou: f32,
    config: PathBuf,
}

/// Arguments for the standalone TPU inference test: run a model on a single
/// image file and write an annotated result image.
#[derive(Debug)]
struct DetectCli {
    model: PathBuf,
    input: PathBuf,
    output: PathBuf,
    classes: i32,
    conf: f32,
    iou: f32,
}

/// Arguments for the camera capture test: grab a single frame and save it,
/// discarding the first few frames so the sensor's exposure/white-balance can
/// settle (warm up).
#[derive(Debug)]
struct CaptureCli {
    camera: String,
    output: PathBuf,
    warmup: u32,
    /// `--bucket`:额外跑一遍桶色检测,用来对着真桶标定颜色/距离,不用开整车。
    bucket: bool,
}

/// Arguments for manual arm debugging: set all three servo angles directly.
#[derive(Debug)]
struct ArmTestCli {
    arm: String,
    servo0: f32,
    servo1: f32,
    servo2: f32,
    time_ms: i32,
    config: PathBuf,
}

/// Arguments for the direct chassis test: drive/brake/reverse phases through
/// the same `Motor::open` handshake the hunter uses, so wheel direction can
/// be observed without the camera/TPU pipeline.
#[derive(Debug)]
struct MotorTestCli {
    motor: String,
    speed: i32,
    config: PathBuf,
}

#[derive(Debug)]
enum Command {
    Hunt(Cli),
    Serve(WebConfig),
    Detect(DetectCli),
    Capture(CaptureCli),
    ArmTest(ArmTestCli),
    MotorTest(MotorTestCli),
}

impl Default for Cli {
    fn default() -> Self {
        Self {
            model: PathBuf::new(),
            camera: "/dev/cvi-usb-camera0".to_string(),
            motor: "/dev/ttyS3".to_string(),
            arm: "/dev/ttyS2".to_string(),
            frames: None,
            classes: 1,
            conf: 0.5,
            iou: 0.5,
            config: PathBuf::from(DEFAULT_CONFIG_PATH),
        }
    }
}

impl Default for DetectCli {
    fn default() -> Self {
        Self {
            model: PathBuf::new(),
            input: PathBuf::new(),
            output: PathBuf::from("detect_out.jpg"),
            classes: 1,
            conf: 0.5,
            iou: 0.5,
        }
    }
}

impl Default for CaptureCli {
    fn default() -> Self {
        Self {
            camera: "/dev/cvi-usb-camera0".to_string(),
            output: PathBuf::from("capture.jpg"),
            warmup: 30,
            bucket: false,
        }
    }
}

impl Default for ArmTestCli {
    fn default() -> Self {
        Self {
            arm: "/dev/ttyS2".to_string(),
            servo0: 0.0,
            servo1: 0.0,
            servo2: 0.0,
            time_ms: 1000,
            config: PathBuf::from(DEFAULT_CONFIG_PATH),
        }
    }
}

fn main() {
    let _ = boot_elapsed_ms();
    let argv: Vec<String> = env::args().skip(1).collect();
    boot_stage_log("main_enter", &format!("args={argv:?}"));
    let command = match parse_cli(argv.into_iter()) {
        Ok(command) => command,
        Err(message) => {
            boot_stage_log("cli_err", &message);
            eprintln!("{message}");
            print_usage();
            std::process::exit(2);
        }
    };

    match command {
        Command::Hunt(cli) => {
            install_signal_handlers();
            run_hunt(cli);
        }
        Command::Serve(web) => {
            config::init(config::load(&web.config_path));
            let runtime = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .expect("failed to build tokio runtime");
            if let Err(err) = runtime.block_on(serve(web)) {
                eprintln!("[web] server failed: {err}");
                std::process::exit(1);
            }
        }
        Command::Detect(cli) => run_detect(cli),
        Command::Capture(cli) => run_capture(cli),
        Command::ArmTest(cli) => run_armtest(cli),
        Command::MotorTest(cli) => run_motortest(cli),
    }
}

fn run_armtest(cli: ArmTestCli) {
    config::init(config::load(&cli.config));
    let mut arm = match Arm::open(&cli.arm, 115200) {
        Ok(arm) => arm,
        Err(err) => {
            eprintln!("[armtest] failed to open {}: {err}", cli.arm);
            std::process::exit(1);
        }
    };

    let time_ms = cli.time_ms.clamp(0, 10_000);
    arm.set_angle(0, cli.servo0, time_ms);
    arm.set_angle(1, cli.servo1, time_ms);
    arm.set_angle(2, cli.servo2, time_ms);

    eprintln!(
        "[armtest] sent: servo0={:.1} servo1={:.1} servo2={:.1} time_ms={}",
        cli.servo0, cli.servo1, cli.servo2, time_ms
    );
}

fn run_motortest(cli: MotorTestCli) {
    use std::time::{Duration, Instant};

    config::init(config::load(&cli.config));
    let motor_file = config::get().motor;
    let motor_config = MotorConfig {
        device: cli.motor.clone(),
        speed_scale: motor_file.speed_scale,
        min_speed: motor_file.min_speed,
        ppr: motor_file.ppr,
        pwm_freq: motor_file.pwm_freq,
    };
    let mut motor = match Motor::open(&motor_config) {
        Ok(motor) => motor,
        Err(err) => {
            eprintln!("[motortest] failed to open {}: {err}", cli.motor);
            std::process::exit(1);
        }
    };

    let speed = cli.speed.clamp(1, 100);
    // 每 100ms 重发目标转速(与主循环同模式):ESP32 锁存目标值,重发只是保险,
    // 同时避开“发一次就被看门狗/自动复位吐掉”的歧义。相位名先打出来,方便
    // 盯轮子的人对齐时间轴报现象。
    let phases: [(&str, Duration); 4] = [
        ("FORWARD", Duration::from_secs(2)),
        ("BRAKE", Duration::from_secs(1)),
        ("BACKWARD", Duration::from_secs(2)),
        ("STOP", Duration::from_millis(300)),
    ];
    for (label, dur) in phases {
        eprintln!(
            "[motortest] PHASE_{label} speed={speed} for {}ms",
            dur.as_millis()
        );
        let until = Instant::now() + dur;
        while Instant::now() < until {
            match label {
                "FORWARD" => motor.drive(speed, speed),
                "BRAKE" => motor.brake(),
                "BACKWARD" => motor.drive(-speed, -speed),
                _ => motor.standby(),
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }
    eprintln!("[motortest] done; sending CMD_RESET via drop");
}

fn parse_motortest_cli(args: impl Iterator<Item = String>) -> Result<MotorTestCli, String> {
    let mut cli = MotorTestCli {
        motor: "/dev/ttyS1".to_string(),
        speed: 20,
        config: PathBuf::from(DEFAULT_CONFIG_PATH),
    };
    let mut args = args.peekable();

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print_motortest_usage();
                std::process::exit(0);
            }
            "--motor" => cli.motor = take_value(&mut args, "--motor")?,
            "--config" => cli.config = PathBuf::from(take_value(&mut args, "--config")?),
            "--speed" => {
                cli.speed = take_value(&mut args, "--speed")?
                    .parse()
                    .map_err(|_| "--speed expects an integer (1..100)".to_string())?;
            }
            value if value.starts_with('-') => {
                return Err(format!("unknown motortest option: {value}"));
            }
            value => return Err(format!("unexpected motortest argument: {value}")),
        }
    }
    Ok(cli)
}

fn print_motortest_usage() {
    eprintln!(
        "Usage: akars motortest [--motor DEV] [--speed N] [--config PATH]\n\nRuns timed drive/brake/reverse phases straight through the motor protocol\nso wheel direction can be observed with the car lifted. The car MOVES if\nit is on the ground: lift the wheels first.\n\nDefaults:\n  --motor /dev/ttyS1\n  --speed 20\n  --config /root/akars.toml"
    );
}

fn run_hunt(cli: Cli) {
    let t_cfg = Instant::now();
    config::init(config::load(&cli.config));
    boot_stage_log(
        "config",
        &format!(
            "{} ({:.1}ms)",
            cli.config.display(),
            t_cfg.elapsed().as_secs_f64() * 1000.0
        ),
    );

    let motor_file = config::get().motor;
    let motor_config = MotorConfig {
        device: cli.motor.clone(),
        speed_scale: motor_file.speed_scale,
        min_speed: motor_file.min_speed,
        ppr: motor_file.ppr,
        pwm_freq: motor_file.pwm_freq,
    };

    // 相机(含内核 2s VBUS 上电等待与 UVC 枚举)、TPU 模型加载、底盘电机握手、
    // 机械臂开串口+归位+初始脉宽回读彼此访问独立硬件路径，并发启动以消除串行等待。
    let init_wall_start = Instant::now();
    let (
        (camera_res, camera_ms),
        (model_res, model_ms),
        (motor_res, motor_ms),
        (arm_res, arm_ms, boot_pulses),
    ) = std::thread::scope(|s| {
        let camera_handle = s.spawn(|| {
            let t0 = Instant::now();
            boot_stage_log("camera_start", &cli.camera);
            let res = UsbCamera::open(&cli.camera);
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            match &res {
                Ok(camera) => {
                    let info = camera.info();
                    boot_stage_log(
                        "camera_open",
                        &format!(
                            "{} {}x{} format={} connected={} ({:.1}ms)",
                            cli.camera,
                            info.width,
                            info.height,
                            info.format,
                            info.connected,
                            elapsed_ms
                        ),
                    );
                }
                Err(err) => {
                    boot_stage_log(
                        "camera_err",
                        &format!("{err} ({elapsed_ms:.1}ms)"),
                    );
                    eprintln!(
                        "[camera] failed to open {} ({elapsed_ms:.1}ms): {err}",
                        cli.camera
                    );
                }
            }
            (res, elapsed_ms)
        });

        let model_handle = s.spawn(|| {
            let t0 = Instant::now();
            boot_stage_log("model_start", &cli.model.display().to_string());
            let res = open_model(&cli.model);
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            match &res {
                Ok(model) => {
                    let (w, h) = model.input_dimensions();
                    boot_stage_log(
                        "model_open",
                        &format!(
                            "{} {}x{} {:?} ({:.1}ms)",
                            cli.model.display(),
                            w,
                            h,
                            model.input_format(),
                            elapsed_ms
                        ),
                    );
                }
                Err(err) => {
                    boot_stage_log(
                        "model_err",
                        &format!("{err} ({elapsed_ms:.1}ms)"),
                    );
                    eprintln!(
                        "[tpu] failed to open model {} ({elapsed_ms:.1}ms): {err}",
                        cli.model.display()
                    );
                }
            }
            (res, elapsed_ms)
        });

        let motor_handle = s.spawn(|| {
            let t0 = Instant::now();
            boot_stage_log("motor_start", &cli.motor);
            let res = Motor::open(&motor_config);
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            match &res {
                Ok(_) => {
                    boot_stage_log("motor_open", &format!("{} ({:.1}ms)", cli.motor, elapsed_ms));
                }
                Err(err) => {
                    boot_stage_log(
                        "motor_err",
                        &format!("{err} ({elapsed_ms:.1}ms)"),
                    );
                    eprintln!(
                        "[motor] failed to open {} ({elapsed_ms:.1}ms): {err}",
                        cli.motor
                    );
                }
            }
            (res, elapsed_ms)
        });

        let arm_handle = s.spawn(|| {
            let t0 = Instant::now();
            boot_stage_log_buffered("arm_start", &cli.arm);
            let res = Arm::open(&cli.arm, 115200);
            match res {
                Ok(mut arm) => {
                    boot_stage_log_buffered(
                        "arm_open",
                        &format!(
                            "{} ({:.1}ms)",
                            cli.arm,
                            t0.elapsed().as_secs_f64() * 1000.0
                        ),
                    );
                    // 与相机上电等待并行完成机械臂归位与初始舵机脉宽回读，不阻塞首帧抓取；
                    // 使用 grab_pos_boot 合并开机 4 次冗余 sys_sync()，由下方 arm_ready 一次性同步落盘。
                    arm.grab_pos_boot();
                    let pulses = arm.read_all_pulses();
                    boot_stage_log(
                        "arm_ready",
                        &format!(
                            "grab_pos+read_all_pulses p0={:?} p1={:?} p2={:?} ({:.1}ms)",
                            pulses.0,
                            pulses.1,
                            pulses.2,
                            t0.elapsed().as_secs_f64() * 1000.0
                        ),
                    );
                    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    (Ok(arm), elapsed_ms, Some(pulses))
                }
                Err(err) => {
                    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    boot_stage_log(
                        "arm_err",
                        &format!("{err} ({elapsed_ms:.1}ms)"),
                    );
                    eprintln!("[arm] failed to open {} ({elapsed_ms:.1}ms): {err}", cli.arm);
                    (Err(err), elapsed_ms, None)
                }
            }
        });

        let camera_pair = camera_handle.join().expect("camera init thread panicked");
        let model_pair = model_handle.join().expect("model init thread panicked");
        let motor_pair = motor_handle.join().expect("motor init thread panicked");
        let (arm_res, arm_ms, boot_pulses) = arm_handle.join().expect("arm init thread panicked");
        (camera_pair, model_pair, motor_pair, (arm_res, arm_ms, boot_pulses))
    });

    let wall_ms = init_wall_start.elapsed().as_secs_f64() * 1000.0;
    let serial_sum_ms = camera_ms + model_ms + motor_ms + arm_ms;
    boot_stage_log(
        "init_done",
        &format!(
            "parallel wall={wall_ms:.1}ms (camera={camera_ms:.1}ms, model={model_ms:.1}ms, motor={motor_ms:.1}ms, arm={arm_ms:.1}ms, serial_sum={serial_sum_ms:.1}ms)"
        ),
    );

    let camera = match camera_res {
        Ok(camera) => camera,
        Err(_) => std::process::exit(1),
    };
    let model = match model_res {
        Ok(model) => model,
        Err(_) => std::process::exit(1),
    };
    let motor = match motor_res {
        Ok(motor) => motor,
        Err(_) => std::process::exit(1),
    };
    let arm = match arm_res {
        Ok(arm) => arm,
        Err(_) => std::process::exit(1),
    };

    // 抓取/放桶序列跨好几秒,帧数上限会在流程中途把它截断,所以这里不再生效。
    // --frames 仍然接受,让已有的调用方(rootfs test_runner.sh、benchmark)不改也能跑。
    if cli.frames.is_some() {
        eprintln!("[dbg] --frames is ignored; the hunter runs until stopped");
    }

    let robot_config = RobotConfig {
        inference: InferenceConfig {
            classes_num: cli.classes,
            confidence_threshold: cli.conf,
            iou_threshold: cli.iou,
        },
    };

    run_tennis_hunter_with_boot_pulses(camera, model, motor, arm, robot_config, boot_pulses);
}

fn run_detect(cli: DetectCli) {
    let image = match std::fs::read(&cli.input) {
        Ok(bytes) => bytes,
        Err(err) => {
            eprintln!("[detect] failed to read {}: {err}", cli.input.display());
            std::process::exit(1);
        }
    };

    let mut model = match open_model(&cli.model) {
        Ok(model) => model,
        Err(err) => {
            eprintln!("[tpu] failed to open model {}: {err}", cli.model.display());
            std::process::exit(1);
        }
    };

    let config = InferenceConfig {
        classes_num: cli.classes,
        confidence_threshold: cli.conf,
        iou_threshold: cli.iou,
    };

    match model.detect_image(&image, &cli.output, config) {
        Ok(detections) => {
            eprintln!(
                "[detect] {} detection(s) on {}",
                detections.len(),
                cli.input.display()
            );
            for (i, d) in detections.iter().enumerate() {
                eprintln!(
                    "  #{i} class={} score={:.3} box=(cx={:.1}, cy={:.1}, w={:.1}, h={:.1})",
                    d.cls, d.score, d.bbox.x, d.bbox.y, d.bbox.w, d.bbox.h
                );
            }
            eprintln!(
                "[detect] annotated image written to {}",
                cli.output.display()
            );
        }
        Err(err) => {
            eprintln!("[detect] inference failed: {err}");
            std::process::exit(1);
        }
    }
}

fn run_capture(cli: CaptureCli) {
    // 桶色/最小面积的标定同样要看到调好的配置:否则 `capture --bucket` 打出来的
    // 判据和整车实际用的对不上。板端默认路径与其它子命令一致。
    config::init(config::load(std::path::Path::new(DEFAULT_CONFIG_PATH)));
    let mut camera = match UsbCamera::open(&cli.camera) {
        Ok(camera) => {
            let info = camera.info();
            eprintln!(
                "[capture] opened {}: {}x{} format={} connected={}",
                cli.camera, info.width, info.height, info.format, info.connected
            );
            camera
        }
        Err(err) => {
            eprintln!("[capture] failed to open {}: {err}", cli.camera);
            std::process::exit(1);
        }
    };

    // Discard the first few frames so the sensor's auto exposure / white
    // balance can settle before we keep one.
    for i in 0..cli.warmup {
        if let Err(err) = camera.get_frame() {
            eprintln!("[capture] warm-up frame {i} failed: {err}");
            std::process::exit(1);
        }
    }
    if cli.warmup > 0 {
        eprintln!("[capture] discarded {} warm-up frame(s)", cli.warmup);
    }

    let frame = match camera.get_frame() {
        Ok(frame) => frame,
        Err(err) => {
            eprintln!("[capture] failed to capture frame: {err}");
            std::process::exit(1);
        }
    };

    // ── 桶色检测(--bucket):对着真桶标定颜色/距离,不用开整车 ──
    if cli.bucket {
        let (w, h) = (frame.width as i32, frame.height as i32);
        // 本分支取帧路径固定返回 YUV422 planar。
        let planar = akars::camera::PlanarFormat::I422;
        let bcfg = config::get().bucket;
        match akars::bucket::detect_bucket(&frame.pixels, w, h, planar, bcfg.min_area_fullres) {
            Some(r) => eprintln!(
                "[bucket] found area={:.3} ({:.0}% of frame) box=({},{},{},{}) center=({},{})",
                r.area_ratio,
                r.area_ratio * 100.0,
                r.x,
                r.y,
                r.w,
                r.h,
                r.cx,
                r.cy
            ),
            None => eprintln!(
                "[bucket] not found (min_area={} full-res px)",
                bcfg.min_area_fullres
            ),
        }
        // 判不出来时最有用的一条:桶的实际色相落在哪。
        let color = akars::bucket::target_color();
        match akars::bucket::bucket_color_stats(&frame.pixels, w, h, planar) {
            Some((hue, sat, val, n)) => eprintln!(
                "[bucket] coloured pixels: mean H={hue} S={sat} V={val} (n={n}, 目标色 {} 判据 {} 且 S≥{} V≥{})",
                color.name,
                color.hue_window_label(),
                color.min_sat,
                color.min_val
            ),
            None => eprintln!("[bucket] no coloured pixels in view (S/V 下限全灭)"),
        }
    }

    if let Err(err) = akars::image_bridge::save_yuv422p(
        &frame.pixels,
        frame.width as i32,
        frame.height as i32,
        &cli.output,
    ) {
        eprintln!("[capture] failed to write {}: {err}", cli.output.display());
        std::process::exit(1);
    }

    eprintln!(
        "[capture] wrote {}x{} frame to {}",
        frame.width,
        frame.height,
        cli.output.display()
    );
}

fn parse_cli(args: impl Iterator<Item = String>) -> Result<Command, String> {
    let mut args = args.peekable();
    match args.peek().map(String::as_str) {
        Some("serve") => {
            args.next();
            parse_serve_cli(args).map(Command::Serve)
        }
        Some("detect") => {
            args.next();
            parse_detect_cli(args).map(Command::Detect)
        }
        Some("capture") => {
            args.next();
            parse_capture_cli(args).map(Command::Capture)
        }
        Some("armtest") => {
            args.next();
            parse_armtest_cli(args).map(Command::ArmTest)
        }
        Some("motortest") => {
            args.next();
            parse_motortest_cli(args).map(Command::MotorTest)
        }
        _ => parse_hunt_cli(args).map(Command::Hunt),
    }
}

fn parse_armtest_cli(args: impl Iterator<Item = String>) -> Result<ArmTestCli, String> {
    let mut cli = ArmTestCli::default();
    let mut args = args.peekable();
    let mut positional: Vec<f32> = Vec::with_capacity(3);

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print_armtest_usage();
                std::process::exit(0);
            }
            "--arm" => cli.arm = take_value(&mut args, "--arm")?,
            "--config" => cli.config = PathBuf::from(take_value(&mut args, "--config")?),
            "--time" => {
                cli.time_ms = take_value(&mut args, "--time")?
                    .parse()
                    .map_err(|_| "--time expects an integer (ms)".to_string())?;
            }
            value if value.starts_with('-') => {
                return Err(format!("unknown armtest option: {value}"));
            }
            value => {
                if positional.len() >= 3 {
                    return Err(format!("unexpected armtest argument: {value}"));
                }
                let angle = value
                    .parse::<f32>()
                    .map_err(|_| format!("invalid angle value: {value}"))?;
                positional.push(angle);
            }
        }
    }

    if positional.len() != 3 {
        return Err(
            "armtest expects exactly 3 angle arguments: <servo0> <servo1> <servo2>".to_string(),
        );
    }

    cli.servo0 = positional[0];
    cli.servo1 = positional[1];
    cli.servo2 = positional[2];
    Ok(cli)
}

fn parse_hunt_cli(args: impl Iterator<Item = String>) -> Result<Cli, String> {
    let mut cli = Cli::default();
    let mut args = args.peekable();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print_usage();
                std::process::exit(0);
            }
            "--camera" => cli.camera = take_value(&mut args, "--camera")?,
            "--motor" => cli.motor = take_value(&mut args, "--motor")?,
            "--arm" => cli.arm = take_value(&mut args, "--arm")?,
            "--config" => cli.config = PathBuf::from(take_value(&mut args, "--config")?),
            "--frames" => {
                cli.frames = Some(
                    take_value(&mut args, "--frames")?
                        .parse()
                        .map_err(|_| "--frames expects an integer".to_string())?,
                );
            }
            "--classes" => {
                cli.classes = take_value(&mut args, "--classes")?
                    .parse()
                    .map_err(|_| "--classes expects an integer".to_string())?;
            }
            "--conf" => {
                cli.conf = take_value(&mut args, "--conf")?
                    .parse()
                    .map_err(|_| "--conf expects a float".to_string())?;
            }
            "--iou" => {
                cli.iou = take_value(&mut args, "--iou")?
                    .parse()
                    .map_err(|_| "--iou expects a float".to_string())?;
            }
            value if value.starts_with('-') => return Err(format!("unknown option: {value}")),
            value => {
                if cli.model.as_os_str().is_empty() {
                    cli.model = PathBuf::from(value);
                } else {
                    return Err(format!("unexpected positional argument: {value}"));
                }
            }
        }
    }

    if cli.model.as_os_str().is_empty() {
        return Err("missing cvimodel path".to_string());
    }
    Ok(cli)
}

fn parse_serve_cli(args: impl Iterator<Item = String>) -> Result<WebConfig, String> {
    let mut config = WebConfig::default();
    let mut args = args.peekable();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print_web_usage();
                std::process::exit(0);
            }
            "--listen" => {
                config.listen = take_value(&mut args, "--listen")?
                    .parse::<SocketAddr>()
                    .map_err(|_| {
                        "--listen expects HOST:PORT, for example 0.0.0.0:8080".to_string()
                    })?;
            }
            "--motor" => config.motor_device = take_value(&mut args, "--motor")?,
            "--arm" => config.arm_device = take_value(&mut args, "--arm")?,
            "--config" => config.config_path = PathBuf::from(take_value(&mut args, "--config")?),
            "--mock" => config.mock = true,
            value if value.starts_with('-') => {
                return Err(format!("unknown serve option: {value}"));
            }
            value => return Err(format!("unexpected serve argument: {value}")),
        }
    }
    Ok(config)
}

fn parse_detect_cli(args: impl Iterator<Item = String>) -> Result<DetectCli, String> {
    let mut cli = DetectCli::default();
    let mut positional = 0;
    let mut args = args.peekable();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print_detect_usage();
                std::process::exit(0);
            }
            "-o" | "--out" => cli.output = PathBuf::from(take_value(&mut args, "--out")?),
            "--classes" => {
                cli.classes = take_value(&mut args, "--classes")?
                    .parse()
                    .map_err(|_| "--classes expects an integer".to_string())?;
            }
            "--conf" => {
                cli.conf = take_value(&mut args, "--conf")?
                    .parse()
                    .map_err(|_| "--conf expects a float".to_string())?;
            }
            "--iou" => {
                cli.iou = take_value(&mut args, "--iou")?
                    .parse()
                    .map_err(|_| "--iou expects a float".to_string())?;
            }
            value if value.starts_with('-') => {
                return Err(format!("unknown detect option: {value}"));
            }
            value => {
                match positional {
                    0 => cli.model = PathBuf::from(value),
                    1 => cli.input = PathBuf::from(value),
                    _ => return Err(format!("unexpected detect argument: {value}")),
                }
                positional += 1;
            }
        }
    }

    if cli.model.as_os_str().is_empty() {
        return Err("missing cvimodel path".to_string());
    }
    if cli.input.as_os_str().is_empty() {
        return Err("missing input image path".to_string());
    }
    Ok(cli)
}

fn parse_capture_cli(args: impl Iterator<Item = String>) -> Result<CaptureCli, String> {
    let mut cli = CaptureCli::default();
    let mut positional = 0;
    let mut args = args.peekable();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print_capture_usage();
                std::process::exit(0);
            }
            "--camera" => cli.camera = take_value(&mut args, "--camera")?,
            "-o" | "--out" => cli.output = PathBuf::from(take_value(&mut args, "--out")?),
            "--warmup" => {
                cli.warmup = take_value(&mut args, "--warmup")?
                    .parse()
                    .map_err(|_| "--warmup expects a non-negative integer".to_string())?;
            }
            "--bucket" => cli.bucket = true,
            value if value.starts_with('-') => {
                return Err(format!("unknown capture option: {value}"));
            }
            value => {
                match positional {
                    0 => cli.output = PathBuf::from(value),
                    _ => return Err(format!("unexpected capture argument: {value}")),
                }
                positional += 1;
            }
        }
    }
    Ok(cli)
}

fn take_value(
    args: &mut std::iter::Peekable<impl Iterator<Item = String>>,
    option: &str,
) -> Result<String, String> {
    args.next()
        .ok_or_else(|| format!("{option} expects a value"))
}

fn print_usage() {
    eprintln!(
        "Usage:\n  akars <model.cvimodel> [--camera DEV] [--motor DEV] [--arm DEV] [--config PATH] [--frames N] [--classes N] [--conf X] [--iou X]\n  akars serve [--listen HOST:PORT] [--motor DEV] [--arm DEV] [--config PATH] [--mock]\n  akars detect <model.cvimodel> <image> [--out PATH] [--classes N] [--conf X] [--iou X]\n  akars capture [output.jpg] [--camera DEV] [--out PATH] [--warmup N]\n  akars armtest <servo0> <servo1> <servo2> [--arm DEV] [--time MS] [--config PATH]\n  akars motortest [--motor DEV] [--speed N] [--config PATH]"
    );
}

fn print_capture_usage() {
    eprintln!(
        "Usage: akars capture [output.jpg] [--camera DEV] [--out PATH] [--warmup N] [--bucket]\n\nGrabs a single JPEG frame from the camera, discarding the first N frames so the\nsensor's auto exposure / white balance can settle (warm up).\n\nWith --bucket it also runs the bucket-colour detector on that frame and reports the\nblob it would chase, the area ratio (放球阈值 0.90 / 制动阈值 0.70), and the mean\nH/S/V of the coloured pixels — so the colour thresholds can be calibrated against\nthe real bucket without driving the car.\n\nDefaults:\n  --camera /dev/cvi-usb-camera0\n  --out capture.jpg\n  --warmup 30"
    );
}

fn print_detect_usage() {
    eprintln!(
        "Usage: akars detect <model.cvimodel> <image> [--out PATH] [--classes N] [--conf X] [--iou X]\n\nRuns the TPU model on a single image and writes a copy with detection boxes drawn.\n\nDefaults:\n  --out detect_out.jpg\n  --classes 1\n  --conf 0.5\n  --iou 0.5"
    );
}

fn print_web_usage() {
    eprintln!(
        "Usage: akars serve [--listen HOST:PORT] [--motor DEV] [--arm DEV] [--config PATH] [--mock]\n\nDefaults:\n  --listen 0.0.0.0:8080\n  --motor /dev/ttyS3\n  --arm /dev/ttyS2\n  --config /root/akars.toml"
    );
}

fn print_armtest_usage() {
    eprintln!(
        "Usage: akars armtest <servo0> <servo1> <servo2> [--arm DEV] [--time MS] [--config PATH]\n\nSets three arm servo angles directly for debugging.\n\nDefaults:\n  --arm /dev/ttyS2\n  --time 1000"
    );
}
