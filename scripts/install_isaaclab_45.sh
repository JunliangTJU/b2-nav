#!/usr/bin/env bash
# Legacy Conda option. Use install_isaaclab_v3.sh for the current training route.
# Run this yourself after installing/initializing Conda. No simulator download.
set -eo pipefail
TASK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VLN_RUNTIME="${VLN_RUNTIME:-$TASK_ROOT/.runtime}"
LAB_DIR="${VLN_ISAACLAB_DIR:-$VLN_RUNTIME/IsaacLab}"
SIM_DIR="${VLN_ISAACSIM_DIR:-$VLN_RUNTIME/isaacsim}"
ENV_NAME="vln-ppo"
if ! command -v conda >/dev/null 2>&1; then
    echo '请先安装 Conda，并将 conda 加入 PATH。' >&2
    exit 1
fi
source "$(conda info --base)/etc/profile.d/conda.sh"
if [[ ! -x "$SIM_DIR/python.sh" || ! -f "$SIM_DIR/setup_conda_env.sh" ]]; then
    echo "找不到既有Isaac Sim: $SIM_DIR" >&2
    exit 1
fi
if [[ -e "$LAB_DIR" ]]; then
    if [[ ! -d "$LAB_DIR/.git" ]] || [[ "$(git -C "$LAB_DIR" describe --tags --exact-match HEAD 2>/dev/null)" != v2.0.2 ]]; then
        echo "$LAB_DIR 已存在且不是v2.0.2，请使用VLN_ISAACLAB_DIR指定一个新目录。" >&2
        exit 1
    fi
else
    git clone --depth 1 --branch v2.0.2 https://github.com/isaac-sim/IsaacLab.git "$LAB_DIR"
fi
cd "$LAB_DIR"
if [[ -e _isaac_sim || -L _isaac_sim ]]; then
    if [[ "$(readlink -f _isaac_sim)" != "$(readlink -f "$SIM_DIR")" ]]; then
        echo '_isaac_sim已指向其他目录，请检查。' >&2
        exit 1
    fi
else
    ln -s "$SIM_DIR" _isaac_sim
fi
# The official helper configures the activation hooks for the binary installation.
conda activate base
./isaaclab.sh --conda "$ENV_NAME"
conda activate "$ENV_NAME"
if [[ "$CONDA_DEFAULT_ENV" != "$ENV_NAME" ]]; then
    echo '未进入训练环境，停止安装。' >&2
    exit 1
fi
export PIP_CONSTRAINT="$TASK_ROOT/configs/learning/isaaclab_45_constraints.txt"
export PIP_INDEX_URL="${VLN_PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"
# This version pins Torch 2.5.1 and reuses the installed simulator's Python paths.
./isaaclab.sh --install rsl_rl
./isaaclab.sh -p -c "import sys, torch, importlib.metadata as m; print('Python:',sys.executable); print('Isaac Lab:',m.version('isaaclab')); print('RSL-RL:',m.version('rsl-rl-lib')); print('Torch:',torch.__version__); print('GPU:',torch.cuda.is_available()); assert torch.cuda.is_available()"
echo 'Isaac Lab安装完成。新终端运行：'
echo 'source "${CONDA_EXE%/*}/../etc/profile.d/conda.sh"'
echo 'conda activate vln-ppo'
echo "cd $LAB_DIR"
