# 在 Bash 中 source 此文件，仅激活本项目的 ROS 2、媒体工具及运行路径。
export PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
export VLN_RUNTIME="$PROJECT_ROOT/.runtime"
export ISAAC_ROOT="$VLN_RUNTIME/isaacsim"
export VLN_ISAACSIM_DIR="$ISAAC_ROOT"
export ISAAC_PYTHON="$PROJECT_ROOT/scripts/isaac_python.sh"
export VLN_ROS_SETUP="$VLN_RUNTIME/ros/setup.bash"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-72}"
export ROS_LOCALHOST_ONLY="${ROS_LOCALHOST_ONLY:-1}"
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"
if [[ -f /usr/share/vulkan/icd.d/nvidia_icd.json ]]; then
    export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
fi
source "$VLN_ROS_SETUP" || return 1
source "$VLN_RUNTIME/media/setup.bash" || return 1
