#!/usr/bin/env bash
# 完整构建脚本 - 包含所有依赖设置

set -e

echo "=========================================="
echo "RoboLab C++ 项目构建脚本"
echo "=========================================="

# 设置环境变量
export PATH="/tmp/cmake-3.28.1-linux-x86_64/bin:/tmp/cargo/bin:$PATH"
export RUSTUP_HOME=/tmp/rustup
export CARGO_HOME=/tmp/cargo
export PKG_CONFIG_PATH="/tmp/libusb-install/lib/pkgconfig:/tmp/libjpeg-turbo-install/lib/pkgconfig:$PKG_CONFIG_PATH"

echo ""
echo "检查依赖..."
echo "CMake版本: $(cmake --version | head -1)"
echo "Cargo版本: $(cargo --version)"
echo ""

# 进入构建目录
cd /home/heinrich/RoboLab/build

echo "开始构建..."
echo ""

# 执行构建
make -j$(nproc) 2>&1

echo ""
echo "=========================================="
echo "构建完成!"
echo "=========================================="
