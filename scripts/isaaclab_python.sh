#!/usr/bin/env bash
# Explicit venv interpreter plus Isaac binary libraries. Do not use isaaclab.sh -p.
set -eo pipefail
TASK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TRAIN_VENV="${VLN_PPO_VENV:-$TASK_ROOT/.venv-isaaclab}"
export VLN_RUNTIME="$TASK_ROOT/.runtime"
SIM_DIR="${VLN_ISAACSIM_DIR:-$VLN_RUNTIME/isaacsim}"
export VLN_ISAACSIM_DIR="$SIM_DIR"
export VLN_ISAACLAB_DIR="${VLN_ISAACLAB_DIR:-$VLN_RUNTIME/IsaacLab}"
unset VLM_API_KEY OPENAI_API_KEY DEEPSEEK_API_KEY VLN_GATEWAY_TOKEN LD_PRELOAD
source "$TASK_ROOT/scripts/isaac_home.bash"
export TMPDIR="$VLN_RUNTIME/training/tmp"
mkdir -p "$TMPDIR"
export TORCH_HOME="$XDG_CACHE_HOME/torch"
export HF_HOME="$XDG_CACHE_HOME/huggingface"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
if [[ ! -x "$TRAIN_VENV/bin/python" || ! -f "$TRAIN_VENV/isaac_runtime_paths.json" ]]; then
    echo '请先运行 bash scripts/install_isaaclab_v3.sh' >&2
    exit 1
fi
export VIRTUAL_ENV="$TRAIN_VENV"
export PATH="$TRAIN_VENV/bin:$VLN_RUNTIME/training/pylibs/bin:$PATH"
# Source setup.bash may already have loaded the ROS overlay in this shell.
# A training process must not load ROS or Kit's old CUDA runtime before Torch.
if [[ -n "${VLN_ROS_ROOT:-}" ]]; then
    LD_LIBRARY_PATH="$(printf '%s' "${LD_LIBRARY_PATH:-}" | tr ':' '\n' | grep -vF "$VLN_ROS_ROOT" | paste -sd ':' - || true)"
    export LD_LIBRARY_PATH
fi
for cuda_lib in "$TRAIN_VENV"/lib/python3.10/site-packages/nvidia/*/lib; do
    if [[ -d "$cuda_lib" ]]; then export LD_LIBRARY_PATH="$cuda_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"; fi
done
unset PYTHONHOME PYTHONPATH
source "$SIM_DIR/setup_conda_env.sh"
# Modules are provided by the venv .pth; venv-installed packages take priority.
unset PYTHONPATH
export PYTHONNOUSERSITE=1
exec "$TRAIN_VENV/bin/python" "$@"
