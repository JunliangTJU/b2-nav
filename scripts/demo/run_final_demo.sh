#!/usr/bin/env bash
# Fresh, full three-stop trial. No waypoint, budget, or control-variant override.
set -euo pipefail
cd -- "$(dirname -- "$0")/../.."
unset DISPLAY WAYLAND_DISPLAY ROS_DOMAIN_ID
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
case "${1:-}" in
  1|revisit) scene=revisit; samples=4 ;;
  2|detour) scene=detour; samples=1 ;;
  *) echo '用法 bash scripts/demo/run_final_demo.sh 1|2 [--p4-only]' >&2; exit 2 ;;
esac
[[ $# == 1 || ( $# == 2 && "$2" == --p4-only ) ]] || exit 2
py=.venv-isaaclab/bin/python
mkdir -p .runtime/logs outputs/videos
for domain in $(seq 55 77); do
    exec 9>".runtime/logs/domain_$domain.lock"
    if flock -n 9; then export ROS_DOMAIN_ID="$domain"; break; fi
done
: "${ROS_DOMAIN_ID:?No available ROS domain}"
tag="p4_${scene}_$(date +%Y%m%d_%H%M%S_%6N)"
dir="outputs/runs/slam/$tag"
log=".runtime/logs/$tag.log"
echo "[$tag] 空图启动，独立会话。日志 $log"
"$py" -B scripts/demo/with_vlm_gateway.py "$tag" bash scripts/isaac_python.sh -B \
    scripts/demo/run_online_nav.py u5 "$tag" --scene "$scene" --samples "$samples" --budget 65 \
    >"$log" 2>&1 || { echo "仿真中止，请检查 $log"; exit 1; }
exec 9>&-
"$py" -B scripts/demo/replay_policy.py "$dir/result.json" --output "$dir/replay.json"
"$py" -B scripts/demo/check_online_mission.py "$tag"
"$py" -B scripts/demo/check_final_run.py "$tag"
if [[ ${2:-} != --p4-only ]]; then
    bash scripts/demo/build_final.sh "$tag"
fi
