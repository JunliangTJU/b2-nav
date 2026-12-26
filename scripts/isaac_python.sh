#!/usr/bin/env bash
# 只在仿真子进程内使用独立 HOME，Kit 和着色器缓存均留在工程目录。
set -e
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
unset VLM_API_KEY OPENAI_API_KEY DEEPSEEK_API_KEY PYTHONHOME PYTHONPATH
source "$root/setup.bash"
export VLN_ROS_LD_LIBRARY_PATH="$LD_LIBRARY_PATH"
export VLN_ROS_PATH="$PATH"
source "$root/scripts/isaac_home.bash"
# 使用 Isaac 自带的 NumPy、Torch 等，只从 ROS 导入消息、rclpy 和 tf2。
export PYTHONPATH="$VLN_ROS_PREFIX/lib/python3.10/site-packages:$VLN_ROS_PREFIX/local/lib/python3.10/dist-packages"
if [[ ! -x "$ISAAC_ROOT/python.sh" ]]; then
    echo "找不到 Isaac Sim 解释器 $ISAAC_ROOT/python.sh" >&2
    exit 1
fi
exec "$ISAAC_ROOT/python.sh" "$@"
