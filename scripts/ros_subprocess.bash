# Isaac 的 Python、Kit 动态库和预加载项不能注入外部 ROS 命令。
unset PYTHONPATH PYTHONHOME PYTHONNOUSERSITE LD_PRELOAD VLN_GATEWAY_TOKEN VLM_API_KEY OPENAI_API_KEY DEEPSEEK_API_KEY
if [[ -n "${VLN_ROS_LD_LIBRARY_PATH:-}" ]]; then
    export LD_LIBRARY_PATH="$VLN_ROS_LD_LIBRARY_PATH"
    export PATH="$VLN_ROS_PATH"
fi
_vln_setup="${VLN_ROS_SETUP:-$(dirname -- "${BASH_SOURCE[0]}")/../.runtime/ros/setup.bash}"
if [[ ! -f "$_vln_setup" ]]; then _vln_setup=/opt/ros/humble/setup.bash; fi
source "$_vln_setup" || return 1
unset _vln_setup
