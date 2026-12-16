#!/bin/sh
# 板端开机自启入口（部署至 SD 卡 rootfs 的 /root/run.sh）
export AKARS_BUCKET_LOG=1
export AKARS_FILE_LOG=/root/last_run.log
mkdir -p /run
if [ -n "${1:-}" ]; then
    set -- "$1"
else
    set --
fi
exec /root/akars /root/yolov8n_tennis_v4.cvimodel --motor /dev/ttyS1 --arm /dev/ttyS2 --config /root/akars.toml "$@" >>/run/akars.log 2>&1 </dev/null
