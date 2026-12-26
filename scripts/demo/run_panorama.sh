#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/../.."
unset DISPLAY WAYLAND_DISPLAY ROS_DOMAIN_ID
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
mkdir -p .runtime/logs outputs/videos
for domain in $(seq 55 77); do
    exec 9>".runtime/logs/domain_$domain.lock"
    if flock -n 9; then export ROS_DOMAIN_ID="$domain"; break; fi
done
: "${ROS_DOMAIN_ID:?No available ROS domain}"
tag="pano_revisit_$(date +%Y%m%d_%H%M%S_%6N)"
log=".runtime/logs/$tag.log"
echo "[$tag] Demo 1 空图启动，异步环视，日志 $log"
py=.venv-isaaclab/bin/python
"$py" -B scripts/demo/with_vlm_gateway.py "$tag" bash scripts/isaac_python.sh -B \
    scripts/demo/run_online_nav.py u5 "$tag" --scene revisit --samples 4 --budget 65 --panorama \
    >"$log" 2>&1 || { echo "仿真中止，请检查 $log"; exit 1; }
exec 9>&-
bash scripts/demo/build_panorama.sh "$tag"
