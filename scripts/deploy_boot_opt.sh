#!/usr/bin/env bash
# 一键将“启动优化版 akars + 精简自启脚本”安全部署到 SD 卡 EXT4 分区（支持 --rollback 一键回滚）。
#
# 用法（在 WSL2 / Linux 中运行，先用 usbipd 将读卡器透传给 WSL）：
#   lsblk -f                                        # 确认 100M ext4 分区，例如 /dev/sde2
#   sudo bash scripts/deploy_boot_opt.sh /dev/sde2  # 备份原文件并部署新版
#   sudo bash scripts/deploy_boot_opt.sh --rollback /dev/sde2  # 一键回滚原厂文件
#   sudo bash scripts/deploy_boot_opt.sh --quiet-log /dev/sde2 # 部署为正式比赛串口静默模式

set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
BINARY="$ROOT/target/riscv64gc-unknown-linux-musl/release/akars"
FAST_RUN="$ROOT/board_run.sh"
FAST_INIT="$ROOT/scripts/chenlongos-init.fast"

ROLLBACK=0
QUIET_LOG=0
DEVICE=""

for arg in "$@"; do
    case "$arg" in
        --rollback) ROLLBACK=1 ;;
        --quiet-log) QUIET_LOG=1 ;;
        -h|--help)
            sed -n '2,11p' "$0"
            exit 0
            ;;
        -*)
            echo "error: unknown option: $arg" >&2
            exit 2
            ;;
        *)
            if [[ -n "$DEVICE" ]]; then
                echo "error: multiple devices specified: $DEVICE and $arg" >&2
                exit 2
            fi
            DEVICE="$arg"
            ;;
    esac
done

if [[ -z "$DEVICE" ]]; then
    echo "error: missing EXT4 partition device (e.g. /dev/sde2)" >&2
    sed -n '2,11p' "$0" >&2
    exit 2
fi

if [[ ${EUID:-$(id -u)} -ne 0 ]]; then
    command -v sudo >/dev/null 2>&1 || { echo "error: root or sudo required" >&2; exit 1; }
    exec sudo -E -- "$0" ${ROLLBACK:+--rollback} ${QUIET_LOG:+--quiet-log} "$DEVICE"
fi

[[ -b "$DEVICE" ]] || { echo "error: not a block device: $DEVICE" >&2; exit 1; }

FSTYPE="$(blkid -o value -s TYPE "$DEVICE" 2>/dev/null || true)"
if [[ "$FSTYPE" != "ext4" ]]; then
    echo "error: $DEVICE filesystem is '${FSTYPE:-unknown}', expected 'ext4' (rootfs partition)" >&2
    exit 1
fi

MOUNT_DIR="$(mktemp -d /tmp/akars-deploy.XXXXXX)"
MOUNTED=0
cleanup() {
    local st=$?
    if [[ "$MOUNTED" -eq 1 ]]; then
        sync
        umount "$MOUNT_DIR" || echo "warn: umount $MOUNT_DIR failed" >&2
    fi
    rmdir "$MOUNT_DIR" 2>/dev/null || true
    exit "$st"
}
trap cleanup EXIT INT TERM

mount "$DEVICE" "$MOUNT_DIR"
MOUNTED=1

# 防呆检查：确认是机器人 rootfs 分区
if [[ ! -e "$MOUNT_DIR/root/akars" && ! -d "$MOUNT_DIR/root/AKA-00" ]]; then
    echo "error: $DEVICE does not look like the robot rootfs (/root/akars or /root/AKA-00 missing)" >&2
    exit 1
fi

backup_once() {
    local target="$1"
    local bak="${target}.bak_orig"
    if [[ -e "$target" && ! -e "$bak" ]]; then
        cp -a "$target" "$bak"
        echo "[backup] saved original $target -> $bak"
    fi
}

if [[ "$ROLLBACK" -eq 1 ]]; then
    echo "=== 回滚原厂文件 ==="
    for f in root/akars root/run.sh usr/bin/chenlongos-init; do
        if [[ -e "$MOUNT_DIR/${f}.bak_orig" ]]; then
            cp -a "$MOUNT_DIR/${f}.bak_orig" "$MOUNT_DIR/${f}"
            echo "[rollback] restored /$f"
        else
            echo "[skip] no backup found for /$f"
        fi
    done
    sync
    echo "=== 回滚完成，可以安全拔卡 ==="
    exit 0
fi

[[ -f "$BINARY" ]] || { echo "error: release binary missing: $BINARY (run scripts/build.sh first)" >&2; exit 1; }
[[ -f "$FAST_RUN" ]] || { echo "error: missing $FAST_RUN" >&2; exit 1; }
[[ -f "$FAST_INIT" ]] || { echo "error: missing $FAST_INIT" >&2; exit 1; }

# 1) 首次部署时保留原厂备份（绝不覆盖已有 .bak_orig）
backup_once "$MOUNT_DIR/root/akars"
backup_once "$MOUNT_DIR/root/run.sh"
backup_once "$MOUNT_DIR/usr/bin/chenlongos-init"

# 2) 部署新版 akars（去除 CRLF，确保可执行权限）
install -m 0755 "$BINARY" "$MOUNT_DIR/root/akars"
echo "[deploy] installed /root/akars ($(du -h "$MOUNT_DIR/root/akars" | cut -f1))"

# 3) 部署精简版 /root/run.sh（强制 LF 换行）
sed 's/\r$//' "$FAST_RUN" > "$MOUNT_DIR/root/run.sh"
chmod 0755 "$MOUNT_DIR/root/run.sh"
echo "[deploy] installed streamlined /root/run.sh"

# 4) 部署精简版 /usr/bin/chenlongos-init（保留原 /usr/bin/starry-run-case-tests 软链）
if [[ -d "$MOUNT_DIR/usr/bin" ]]; then
    sed 's/\r$//' "$FAST_INIT" > "$MOUNT_DIR/usr/bin/chenlongos-init"
    if [[ "$QUIET_LOG" -eq 1 ]]; then
        sed -i 's|LOG_TARGET="${AKARS_LOG_TARGET:-/dev/console}"|LOG_TARGET="${AKARS_LOG_TARGET:-/run/akars.log}"|' \
            "$MOUNT_DIR/usr/bin/chenlongos-init"
        echo "[deploy] installed /usr/bin/chenlongos-init (quiet serial -> /run/akars.log)"
    else
        echo "[deploy] installed /usr/bin/chenlongos-init (boot-profile serial -> /dev/console)"
    fi
    chmod 0755 "$MOUNT_DIR/usr/bin/chenlongos-init"
    # 确保 /usr/bin/starry-run-case-tests 指向 chenlongos-init（与原厂镜像一致）
    if [[ ! -e "$MOUNT_DIR/usr/bin/starry-run-case-tests" ]]; then
        ln -sf chenlongos-init "$MOUNT_DIR/usr/bin/starry-run-case-tests"
        echo "[deploy] ensured symlink /usr/bin/starry-run-case-tests -> chenlongos-init"
    fi
fi

# 5) 预先在卡上创建空的 /root/last_run.log，彻底避开 rsext4 新建目录项在直接断电时丢失的风险；
#    同时确保回退入口 /etc/init.d/chenlongos-akars 也默认导出 AKARS_FILE_LOG=/root/last_run.log。
: > "$MOUNT_DIR/root/last_run.log"
chmod 0644 "$MOUNT_DIR/root/last_run.log"
echo "[deploy] pre-created empty /root/last_run.log"

if [[ -f "$MOUNT_DIR/etc/init.d/chenlongos-akars" ]]; then
    if ! grep -q 'AKARS_FILE_LOG' "$MOUNT_DIR/etc/init.d/chenlongos-akars"; then
        sed -i '/^LOG=\/run\/akars\.log/a export AKARS_FILE_LOG="${AKARS_FILE_LOG-/root/last_run.log}"' \
            "$MOUNT_DIR/etc/init.d/chenlongos-akars"
        echo "[deploy] ensured AKARS_FILE_LOG in /etc/init.d/chenlongos-akars"
    fi
fi

sync
echo "=== 部署完成并已 sync，即将自动卸载 ==="
