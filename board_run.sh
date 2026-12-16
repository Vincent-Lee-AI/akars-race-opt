#!/bin/sh
# 精简版板端开机自启入口（部署至 SD 卡 EXT4 分区的 /root/run.sh）
# 说明：
# 1. akars 在 Motor::open / Arm::open 内部已通过 /dev/pinmux 自动完成 UART1/UART2
#    引脚复用，无需再额外运行 /usr/bin/pinmux_tool。
# 2. 使用 exec 直接替换当前 shell 进程，避免残留多余的 ash 进程。
# 3. AKARS_LOG_TARGET 控制日志去向：
#    - 串口计时调试阶段（默认）：/dev/console（串口实时打印 [boot +xxxms] 各阶段打点）
#    - 正式比赛跑分阶段：/run/akars.log（避免 115200 串口同步打印拖慢帧率与启动）
# 4. 如需关闭 EXT4 黑匣子同步写盘以追求极限启动/帧率，可将 AKARS_FILE_LOG 设为空。

export AKARS_BUCKET_LOG="${AKARS_BUCKET_LOG:-1}"
export AKARS_FILE_LOG="${AKARS_FILE_LOG-/root/last_run.log}"
LOG_TARGET="${AKARS_LOG_TARGET:-/dev/console}"

[ -d /run ] || mkdir -p /run

if [ "$LOG_TARGET" = "/dev/console" ] && [ -c /dev/console ]; then
    exec /root/akars /root/yolov8n_tennis_v4.cvimodel \
        --motor /dev/ttyS1 --arm /dev/ttyS2 --config /root/akars.toml \
        "$@" </dev/null >/dev/console 2>&1
else
    exec /root/akars /root/yolov8n_tennis_v4.cvimodel \
        --motor /dev/ttyS1 --arm /dev/ttyS2 --config /root/akars.toml \
        "$@" </dev/null >>/run/akars.log 2>&1
fi
