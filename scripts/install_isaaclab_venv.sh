#!/usr/bin/env bash
# Isaac Sim 4.5 binaries + Isaac Lab v2.0.2 + ordinary Python3.10 venv.
# Legacy torch 2.5.1 setup. Use install_isaaclab_v3.sh for the current training route.
set -eo pipefail
TASK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VLN_RUNTIME="${VLN_RUNTIME:-$TASK_ROOT/.runtime}"
LAB_DIR="${VLN_ISAACLAB_DIR:-$VLN_RUNTIME/IsaacLab}"
SIM_DIR="${VLN_ISAACSIM_DIR:-$VLN_RUNTIME/isaacsim}"
TRAIN_VENV="${VLN_PPO_VENV:-$TASK_ROOT/.venv-isaaclab}"
export VLN_ISAACSIM_DIR="$SIM_DIR"
if [[ "$(realpath -m "$TRAIN_VENV")" == "$(realpath -m "$TASK_ROOT/.venv-vlm")" ]]; then
    echo '请使用独立训练venv，保留现有VLM环境。' >&2
    exit 1
fi
if [[ ! -f "$SIM_DIR/setup_conda_env.sh" ]]; then
    echo "Isaac Sim路径无效: $SIM_DIR" >&2
    exit 1
fi
unset PYTHONHOME PYTHONPATH
if [[ ! -e "$TRAIN_VENV" ]]; then
    /usr/bin/python3.10 -m venv "$TRAIN_VENV"
fi
if [[ ! -x "$TRAIN_VENV/bin/python" ]]; then
    echo "不是有效venv: $TRAIN_VENV" >&2
    exit 1
fi
export VIRTUAL_ENV="$TRAIN_VENV"
export PATH="$TRAIN_VENV/bin:$PATH"
"$TRAIN_VENV/bin/python" -c 'import sys; assert sys.version_info[:2]==(3,10); assert sys.prefix!=sys.base_prefix'
if [[ -e "$LAB_DIR" ]]; then
    if [[ ! -d "$LAB_DIR/.git" ]] || [[ "$(git -C "$LAB_DIR" describe --tags --exact-match HEAD 2>/dev/null)" != v2.0.2 ]]; then
        echo "$LAB_DIR 已存在且不是v2.0.2，请用VLN_ISAACLAB_DIR指定新目录。" >&2
        exit 1
    fi
else
    git clone --depth 1 --branch v2.0.2 https://github.com/isaac-sim/IsaacLab.git "$LAB_DIR"
fi
if [[ -e "$LAB_DIR/_isaac_sim" || -L "$LAB_DIR/_isaac_sim" ]]; then
    [[ "$(readlink -f "$LAB_DIR/_isaac_sim")" == "$(readlink -f "$SIM_DIR")" ]] || { echo '_isaac_sim指向了其他目录' >&2; exit 1; }
else
    ln -s "$SIM_DIR" "$LAB_DIR/_isaac_sim"
fi
source "$SIM_DIR/setup_conda_env.sh"
"$TRAIN_VENV/bin/python" "$TASK_ROOT/learning/isaaclab_paths.py"
unset PYTHONPATH
export PYTHONNOUSERSITE=1
export PIP_CONSTRAINT="$TASK_ROOT/configs/learning/isaaclab_45_constraints.txt"
export PIP_INDEX_URL="${VLN_PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"
"$TRAIN_VENV/bin/python" -m pip install --upgrade 'pip<26' 'setuptools<81' wheel toml
# Explicit interpreter: pip installs only into this venv, not Isaac's Python.
"$TRAIN_VENV/bin/python" -m pip install --no-build-isolation \
 -e "$LAB_DIR/source/isaaclab" \
 -e "$LAB_DIR/source/isaaclab_assets" \
 -e "$LAB_DIR/source/isaaclab_tasks" \
 -e "$LAB_DIR/source/isaaclab_rl[rsl_rl,rl-games,sb3]" \
 -e "$LAB_DIR/source/isaaclab_mimic"
"$TRAIN_VENV/bin/python" -c "import sys,torch,importlib.metadata as m; print('Python:',sys.executable); print('Isaac Lab:',m.version('isaaclab')); print('RSL-RL:',m.version('rsl-rl-lib')); print('Torch:',torch.__version__); print('GPU:',torch.cuda.is_available()); assert torch.cuda.is_available()"
echo '安装完成，后续用 scripts/isaaclab_python.sh 运行训练脚本。'
