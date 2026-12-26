#!/usr/bin/env bash
#
# 在 Isaac Sim 完整界面中打开项目场景
#
# 用法：
#     scripts/open_gui.sh                  # 默认 room_debug
#     scripts/open_gui.sh office_nav
#     scripts/open_gui.sh warehouse_nav
#     scripts/open_gui.sh --list           # 列出可用场景
#
# 说明：Isaac Sim 的 Python 集成有两种启动配置，界面差别很大 ——
#   isaacsim.exp.full.kit         ← 本脚本使用，含完整编辑器（菜单/面板/视口）
#   isaacsim.exp.base.python.kit  ← python.sh / SimulationApp 使用，无编辑器界面
# 因此本脚本走 isaac-sim.sh --exec，由 Isaac Sim 自己先起来，再把场景脚本喂进去。
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
ISAAC_ROOT="${ISAAC_ROOT:-$PROJECT_ROOT/.runtime/isaacsim}"
unset DEEPSEEK_API_KEY VLM_API_KEY OPENAI_API_KEY VLN_GATEWAY_TOKEN PYTHONHOME PYTHONPATH
export VLN_RUNTIME="$PROJECT_ROOT/.runtime"
source "$SCRIPT_DIR/isaac_home.bash"

if [[ ! -x "$ISAAC_ROOT/isaac-sim.sh" ]]; then
    echo "❌ 找不到 Isaac Sim 启动脚本: $ISAAC_ROOT/isaac-sim.sh" >&2
    echo "   可用环境变量 ISAAC_ROOT 指定安装位置。" >&2
    exit 1
fi

# --list 走轻量路径，不必启动整个仿真
if [[ "${1:-}" == "--list" ]]; then
    export PROJECT_ROOT
    exec "$ISAAC_ROOT/python.sh" "$PROJECT_ROOT/sim/launch_scene.py" --list
fi

# --exec 无法给脚本传参，改用环境变量注入场景编号
export PROJECT_ROOT
export PROJECT_SCENE="${1:-room_debug}"
export PROJECT_PLAY="${PROJECT_PLAY:-0}"
export PROJECT_NO_ROBOT="${PROJECT_NO_ROBOT:-0}"

echo "在 Isaac Sim 完整界面中打开场景: $PROJECT_SCENE"
echo "（首启动需编译着色器，约 3 分钟；之后约 10~60 秒）"
echo

exec "$ISAAC_ROOT/isaac-sim.sh" --exec "$PROJECT_ROOT/sim/launch_scene.py"
