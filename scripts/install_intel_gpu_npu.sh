#!/usr/bin/env bash
set -euo pipefail

if [ "$(id -u)" -ne 0 ]; then
    echo "请使用 sudo 运行此脚本：sudo bash $0" >&2
    exit 1
fi

TARGET_USER="${SUDO_USER:-ubuntu}"
if ! id "$TARGET_USER" >/dev/null 2>&1; then
    echo "目标用户不存在：$TARGET_USER" >&2
    exit 1
fi

NPU_DIR="/tmp/intel-npu-driver"
NPU_TAR_URL="https://github.com/intel/linux-npu-driver/releases/download/v1.26.0/linux-npu-driver-v1.26.0.20251125-19665715237-ubuntu2204.tar.gz"
GPU_KEY_URL="https://repositories.intel.com/gpu/intel-graphics.key"
GPU_KEYRING="/usr/share/keyrings/intel-graphics.gpg"
GPU_LIST="/etc/apt/sources.list.d/intel-gpu-jammy.list"
UDEV_RULE="/etc/udev/rules.d/10-intel-vpu.rules"

echo "=== [1/4] 配置 Intel GPU (Ubuntu 22.04 Jammy) 软件源 ==="
mkdir -p /usr/share/keyrings
tmp_key=$(mktemp)
trap 'rm -f "$tmp_key"' EXIT
curl -fsSL "$GPU_KEY_URL" -o "$tmp_key"
gpg --dearmor --yes -o "$GPU_KEYRING" "$tmp_key"
chmod 0644 "$GPU_KEYRING"
echo "deb [arch=amd64 signed-by=$GPU_KEYRING] https://repositories.intel.com/gpu/ubuntu jammy unified" > "$GPU_LIST"

echo "=== [2/4] 安装 Intel Arc 核显 OpenCL / Level Zero 运行时 ==="
apt-get update
apt-get install -y intel-opencl-icd libze-intel-gpu1 libze1 clinfo libtbb12

echo "=== [3/4] 安装 Intel NPU (v1.26.0) 用户态驱动与固件 ==="
mkdir -p "$NPU_DIR"
if ! ls "$NPU_DIR"/*.deb >/dev/null 2>&1; then
    echo "未找到预下载的 NPU 安装包，正在从 GitHub 下载..."
    curl -fL --retry 3 -o "$NPU_DIR/linux-npu-driver-v1.26.0-ubuntu2204.tar.gz" "$NPU_TAR_URL"
    tar -xzf "$NPU_DIR/linux-npu-driver-v1.26.0-ubuntu2204.tar.gz" -C "$NPU_DIR"
fi

mapfile -t npu_debs < <(find "$NPU_DIR" -maxdepth 1 -type f -name '*.deb' ! -name '*-dbgsym*' | sort)
if [ "${#npu_debs[@]}" -eq 0 ]; then
    echo "未在 $NPU_DIR 中找到可用的 NPU .deb 安装包" >&2
    exit 1
fi
dpkg -i "${npu_debs[@]}" || true
apt-get install -f -y

echo "=== [4/4] 配置用户组与 NPU/GPU 设备权限 ==="
usermod -aG render,video "$TARGET_USER"
echo 'SUBSYSTEM=="accel", KERNEL=="accel*", GROUP="render", MODE="0660"' > "$UDEV_RULE"
udevadm control --reload-rules
udevadm trigger --subsystem-match=accel || true
if [ -e /dev/accel/accel0 ]; then
    chgrp render /dev/accel/accel0
    chmod 0660 /dev/accel/accel0
fi

echo ""
echo "=== 安装完成，基础检查 ==="
ls -l /dev/dri/renderD128 /dev/accel/accel0 2>&1 || true
clinfo -l 2>&1 || true
echo ""
echo "提示：如果当前终端尚未加载 render 组权限，请执行 'newgrp render' 或重新登录终端后再验证 OpenVINO。"
