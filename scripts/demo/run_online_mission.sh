#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/../.."
unset DISPLAY WAYLAND_DISPLAY
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
# Parallel cold starts reserve separate ROS domains.
mkdir -p .runtime/logs
unset ROS_DOMAIN_ID
for domain in $(seq 55 77); do
    exec 9>".runtime/logs/domain_$domain.lock"
    if flock -n 9; then export ROS_DOMAIN_ID="$domain"; break; fi
done
: "${ROS_DOMAIN_ID:?No available ROS domain}"
task=${1:-u4}
if (($#)); then shift; fi
case "$task" in u4|u5) ;; *) exit 2 ;; esac
tag="${task}_$(date +%Y%m%d_%H%M%S_%6N)"
mkdir -p .runtime/logs outputs/videos
log=".runtime/logs/$tag.log"
echo "[$tag] 从空地图启动，日志 $log"
launch=(bash scripts/isaac_python.sh -B scripts/demo/run_online_nav.py "$task" "$tag" --budget 65 "$@")
launch=(.venv-isaaclab/bin/python -B scripts/demo/with_vlm_gateway.py "$tag" "${launch[@]}")
"${launch[@]}" >"$log" 2>&1 || { echo "仿真异常，请检查 $log"; exit 1; }
grep -F '[online]' "$log" || true
bash scripts/demo/audit_online_mission.sh "$tag"
