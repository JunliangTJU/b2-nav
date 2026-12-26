#!/usr/bin/env bash
# Run the archived two-target scene with the provider-neutral VLM API.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
mode=()
mode_name=--headless
policy=()
scenario=()
suffix=
version=v2
for arg in "$@"; do
    case "$arg" in
        --headless|--windowed) mode_name="$arg" ;;
        --crossing-forklift) scenario=(--crossing-forklift); suffix=_crossing ;;
        --v3-dynamic)
            policy=(--ppo-policy outputs/training/jetbot_ppo/v3_2700_temporal_deploy/exported/policy.pt)
            version=v3_2700_temporal
            export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
            ;;
        --v3-reactive)
            policy=(--ppo-policy outputs/training/jetbot_ppo/v3_2700_dynamic_deploy/exported/policy.pt)
            version=v3_2700_dynamic
            export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
            ;;
        --v3)
            policy=(--ppo-policy outputs/training/jetbot_ppo/v3_2700_deploy/exported/policy.pt)
            version=v3_2700
            export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
            ;;
        *) echo "用法 bash scripts/run_vlm_dual.sh [--v3|--v3-reactive|--v3-dynamic] [--crossing-forklift] [--headless|--windowed]" >&2; exit 2 ;;
    esac
done
case "$mode_name" in
    --headless) mode=(--headless); unset DISPLAY WAYLAND_DISPLAY ;;
    --windowed) ;;
esac
source ./setup.bash
tag="api_${version}${suffix}_$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p outputs/videos
exec /usr/bin/python3 -B scripts/run_language_navigation.py "${mode[@]}" --vlm-backend api --multi-step \
    --instruction '先去前方左侧地面上最近的空木托盘旁停下，再去蓝色运输小车旁边停下' \
    --scene-config configs/scenes/demos/warehouse_complex_pallet.yaml \
    --map outputs/maps/warehouse_complex.yaml --controller ppo "${policy[@]}" "${scenario[@]}" \
    --tag "$tag" --record "outputs/videos/$tag.mp4"
