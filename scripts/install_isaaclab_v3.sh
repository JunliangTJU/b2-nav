#!/usr/bin/env bash
# Rebuild a fresh project-local training venv from the cached Linux cp310 wheels.
set -eo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$root"
export VLN_RUNTIME="$root/.runtime"
export VLN_ISAACSIM_DIR="${VLN_ISAACSIM_DIR:-$VLN_RUNTIME/isaacsim}"
lab="${VLN_ISAACLAB_DIR:-$VLN_RUNTIME/IsaacLab}"
venv="${VLN_PPO_VENV:-$root/.venv-isaaclab}"
cache="$VLN_RUNTIME/training"
unset PYTHONHOME PYTHONPATH VLM_API_KEY OPENAI_API_KEY DEEPSEEK_API_KEY VLN_GATEWAY_TOKEN
source "$root/scripts/isaac_home.bash"
export TMPDIR="$cache/tmp" PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_CACHE_DIR="$cache/cache/lab"
mkdir -p "$TMPDIR"
if [[ -e "$venv" ]]; then
    echo "保留已有环境 $venv。若需重建，请将 VLN_PPO_VENV 设为项目内的新目录。" >&2
    exit 1
fi
if [[ "$(git -C "$lab" rev-parse HEAD)" != b5fa0eb031a2413c182eeb54fa3a9295e8fd867c ]]; then
    echo "缺少 Isaac Lab v2.0.2 源码" >&2
    exit 1
fi
[[ -f "$VLN_ISAACSIM_DIR/setup_conda_env.sh" && -d "$cache/torch-wheels" && -d "$cache/lab-wheels" ]]
if [[ ! -e "$lab/_isaac_sim" ]]; then ln -s "$VLN_ISAACSIM_DIR" "$lab/_isaac_sim"; fi
[[ "$(realpath "$lab/_isaac_sim")" = "$(realpath "$VLN_ISAACSIM_DIR")" ]]
/usr/bin/python3.10 -m venv --without-pip "$venv"
py="$venv/bin/python"
pip_wheel="$cache/torch-wheels/pip-25.3-py3-none-any.whl"
PYTHONPATH="$pip_wheel" "$py" -m pip install --ignore-installed --no-deps "$pip_wheel"
"$py" -m pip install --require-hashes --find-links "$cache/torch-wheels" -r configs/learning/isaaclab_v3_torch.lock
"$py" -m pip install --no-deps --require-hashes --find-links "$cache/lab-wheels" -r configs/learning/isaaclab_v3_lab.lock
# Use the CUDA 12.8 pins above instead of the torch 2.5.1 pin in Lab's setup.py.
"$py" -m pip install --no-build-isolation --no-deps -e "$lab/source/isaaclab" \
    -e "$lab/source/isaaclab_assets" -e "$lab/source/isaaclab_tasks" -e "$lab/source/isaaclab_rl"
source "$VLN_ISAACSIM_DIR/setup_conda_env.sh"
"$py" learning/isaaclab_paths.py
unset PYTHONPATH
"$py" -c 'import torch, torchvision, isaaclab, rsl_rl; print(isaaclab.__version__,torch.__version__,torch.cuda.get_device_name())'
