#!/usr/bin/env python3
"""开机串口日志离线/在线分段计时分析工具（纯标准库）。

用法：
  1) 解析已有串口日志（来自 scripts/boot_profile.ps1、SSCOM、minicom 等）：
     python3 scripts/boot_profile.py --parse boot_profile_20261217_120000.log

  2) 在 WSL/Linux 中直接录制串口（零外部依赖，使用 termios）：
     python3 scripts/boot_profile.py --port /dev/ttyUSB0 --baud 115200
"""

from __future__ import annotations

import argparse
import os
import re
import select
import sys
import termios
import time
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional, Tuple


HOST_TS_RE = re.compile(r"^\[\s*(\d+(?:\.\d+)?)ms\]\s*(.*)$")
AKARS_BOOT_RE = re.compile(r"\[boot \+\s*(\d+)ms\]\s*([^:]+):\s*(.*)$")
KERNEL_BOOT_RE = re.compile(r"Welcome to.*Starry|Primary CPU 0 started|arch\s*=\s*riscv64")
UBOOT_RE = re.compile(r"U-Boot|OpenSBI|fsbl|cv1812|SG2002", re.IGNORECASE)
INIT_RE = re.compile(r"STARRY_GROUPED_AUTORUN_INIT|chenlongos-init|run\.sh")
MOTOR_TIMEOUT_RE = re.compile(r"\[motor\]\s*CMD_INIT:\s*NO REPLY")
INIT_DONE_DETAIL_RE = re.compile(
    r"parallel wall=([\d.]+)ms.*serial_sum=([\d.]+)ms"
)


@dataclass
class BootEvent:
    time_ms: float
    stage: str
    detail: str


def analyze_lines(lines: List[str], source: str = "<stdin>") -> int:
    host_t0: Optional[float] = None
    seen_stages: set[str] = set()
    events: List[Tuple[str, BootEvent]] = []
    host_stage_times: dict[str, float] = {}
    akars_stage_times: dict[str, float] = {}
    parallel_wall: Optional[float] = None
    serial_sum: Optional[float] = None

    for raw in lines:
        m_ts = HOST_TS_RE.match(raw)
        if not m_ts:
            continue
        host_ms = float(m_ts.group(1))
        body = m_ts.group(2)
        if host_t0 is None:
            host_t0 = host_ms
        rel_host = host_ms - host_t0

        if UBOOT_RE.search(body) and "uboot_or_sbi" not in seen_stages:
            seen_stages.add("uboot_or_sbi")
            host_stage_times["uboot_or_sbi"] = rel_host
            events.append(("host", BootEvent(rel_host, "BootROM/FSBL/U-Boot", body.strip())))

        if KERNEL_BOOT_RE.search(body) and "starry_kernel" not in seen_stages:
            seen_stages.add("starry_kernel")
            host_stage_times["starry_kernel"] = rel_host
            events.append(("host", BootEvent(rel_host, "StarryOS Kernel Start", body.strip())))

        if INIT_RE.search(body) and "init_sh" not in seen_stages:
            seen_stages.add("init_sh")
            host_stage_times["init_sh"] = rel_host
            events.append(("host", BootEvent(rel_host, "init.sh -> autorun", body.strip())))

        m_ak = AKARS_BOOT_RE.search(body)
        if m_ak:
            ak_ms = float(m_ak.group(1))
            stage = m_ak.group(2).strip()
            detail = m_ak.group(3).strip()
            key = f"akars_{stage}"
            if key not in seen_stages:
                seen_stages.add(key)
                akars_stage_times[key] = ak_ms
                if key == "akars_config":
                    host_stage_times["akars_config"] = rel_host
                events.append(
                    (
                        "akars",
                        BootEvent(ak_ms, f"akars:{stage}", f"{detail} (host +{rel_host:.1f}ms)"),
                    )
                )
                if stage == "init_done":
                    m_par = INIT_DONE_DETAIL_RE.search(detail)
                    if m_par:
                        parallel_wall = float(m_par.group(1))
                        serial_sum = float(m_par.group(2))

        if MOTOR_TIMEOUT_RE.search(body):
            events.append(("warn", BootEvent(rel_host, "WARN:motor_timeout", body.strip())))

    print()
    print("================ 开机分段计时分析 ================")
    print(f"日志来源: {source}")
    if not events:
        print("未识别到标准启动锚点，请确认串口日志包含 [xxxms] 时间戳或 [boot +xxxms] 行。")
        return 1

    prev_clock = {"host": 0.0, "akars": 0.0, "warn": 0.0}
    for kind, ev in events:
        delta = max(0.0, ev.time_ms - prev_clock[kind])
        clock_tag = "host " if kind == "host" else "akrs " if kind == "akars" else "warn "
        print(
            f"  [{clock_tag}] +{ev.time_ms:8.1f} ms  (Δ {delta:7.1f} ms)  {ev.stage:<24}  {ev.detail}"
        )
        if kind in ("host", "akars"):
            prev_clock[kind] = ev.time_ms

    print("--------------------------------------------------")
    if "uboot_or_sbi" in host_stage_times and "starry_kernel" in host_stage_times:
        d = host_stage_times["starry_kernel"] - host_stage_times["uboot_or_sbi"]
        print(f"  [host] FSBL/OpenSBI/U-Boot 阶段   : ~{d:.1f} ms")
    if "starry_kernel" in host_stage_times and "init_sh" in host_stage_times:
        d = host_stage_times["init_sh"] - host_stage_times["starry_kernel"]
        print(f"  [host] 内核初始化 + EXT4 挂载     : ~{d:.1f} ms")
    if "init_sh" in host_stage_times and "akars_config" in host_stage_times:
        d = host_stage_times["akars_config"] - host_stage_times["init_sh"]
        print(f"  [host] 自启脚本 -> akars 进程入口 : ~{d:.1f} ms")
    if parallel_wall is not None and serial_sum is not None:
        saved = max(0.0, serial_sum - parallel_wall)
        print(
            f"  [akrs] 并行初始化收益: 墙钟 {parallel_wall:.1f} ms vs 串行总和 {serial_sum:.1f} ms"
            f" -> 隐藏重叠 {saved:.1f} ms"
        )
    if "akars_init_done" in akars_stage_times:
        print(f"  [akrs] 并行初始化完成 (进程内)    : {akars_stage_times['akars_init_done']:.1f} ms")
    if "akars_first_infer" in akars_stage_times:
        print(f"  [akrs] 首帧推理完成   (进程内)    : {akars_stage_times['akars_first_infer']:.1f} ms")
    if "akars_first_ball_seen" in akars_stage_times:
        print(f"  [akrs] 首次看到网球   (进程内)    : {akars_stage_times['akars_first_ball_seen']:.1f} ms")
    print("==================================================")
    return 0


def record_serial(port: str, baud: int, out_path: str) -> int:
    if os.name == "nt":
        print(
            "Windows 下请直接使用零依赖 PowerShell 脚本录制：\n"
            f"  powershell -ExecutionPolicy Bypass -File scripts/boot_profile.ps1 -Port {port} -Baud {baud}",
            file=sys.stderr,
        )
        return 2

    baud_map = {
        9600: termios.B9600,
        57600: termios.B57600,
        115200: termios.B115200,
        230400: termios.B230400,
    }
    speed = baud_map.get(baud, termios.B115200)

    import tty

    fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    try:
        attrs = termios.tcgetattr(fd)
        tty.setraw(fd)
        attrs = termios.tcgetattr(fd)
        attrs[4] = speed
        attrs[5] = speed
        termios.tcsetattr(fd, termios.TCSANOW, attrs)
    except Exception:
        os.close(fd)
        raise

    print(f"串口 {port} ({baud} 8N1) 已打开。按 [Enter] 开始录制，然后给机器人上电；按 Ctrl+C 结束并统计...")
    input()

    t0 = time.monotonic()
    buf = b""
    captured: List[str] = []
    with open(out_path, "w", encoding="utf-8") as fp:
        try:
            while True:
                r, _, _ = select.select([fd], [], [], 0.05)
                if not r:
                    continue
                try:
                    chunk = os.read(fd, 4096)
                except BlockingIOError:
                    continue
                if not chunk:
                    continue
                buf += chunk
                while b"\n" in buf:
                    raw_line, buf = buf.split(b"\n", 1)
                    text = raw_line.rstrip(b"\r").decode("utf-8", errors="replace")
                    ms = (time.monotonic() - t0) * 1000.0
                    line = f"[{ms:9.1f}ms] {text}"
                    print(line, flush=True)
                    fp.write(line + "\n")
                    fp.flush()
                    captured.append(line)
                    if "first_ball_seen" in text:
                        print("\n[OK] 已捕获首次看到网球事件，按 Ctrl+C 结束并输出报告。")
        except KeyboardInterrupt:
            if buf:
                text = buf.rstrip(b"\r").decode("utf-8", errors="replace")
                ms = (time.monotonic() - t0) * 1000.0
                line = f"[{ms:9.1f}ms] {text}"
                print(line)
                fp.write(line + "\n")
                captured.append(line)
        finally:
            os.close(fd)

    print(f"\n日志已保存至: {out_path}")
    return analyze_lines(captured, source=out_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="机器人开机串口日志录制与分段计时分析")
    parser.add_argument("--parse", dest="parse_file", help="解析已录制的串口日志文件")
    parser.add_argument("--port", help="Linux/WSL 串口设备路径，例如 /dev/ttyUSB0")
    parser.add_argument("--baud", type=int, default=115200, help="波特率，默认 115200")
    parser.add_argument("--out", help="输出日志文件路径")
    args = parser.parse_args()

    if args.parse_file:
        with open(args.parse_file, "r", encoding="utf-8", errors="replace") as f:
            return analyze_lines(f.readlines(), source=args.parse_file)

    if args.port:
        out = args.out or f"boot_profile_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        return record_serial(args.port, args.baud, out)

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
