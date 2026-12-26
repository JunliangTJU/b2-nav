# 仅在仿真进程使用，避免改写用户已有的 Kit 配置和缓存。
if [[ -z "${XAUTHORITY:-}" && -r "$HOME/.Xauthority" ]]; then
    export XAUTHORITY="$HOME/.Xauthority"
fi
if [[ -f /usr/share/vulkan/icd.d/nvidia_icd.json ]]; then
    export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
fi
export HOME="$VLN_RUNTIME/home"
export XDG_CACHE_HOME="$VLN_RUNTIME/cache"
export XDG_CONFIG_HOME="$VLN_RUNTIME/config"
export XDG_DATA_HOME="$VLN_RUNTIME/data"
export CUDA_CACHE_PATH="$VLN_RUNTIME/cache/cuda"
export OMNI_KIT_CACHE="$VLN_RUNTIME/cache/kit"
export PYTHONNOUSERSITE=1
export PYTHONUTF8=1
mkdir -p "$HOME" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$CUDA_CACHE_PATH"
