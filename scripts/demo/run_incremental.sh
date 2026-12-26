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
mode=${1:-oneway}
opts=(--incremental)
case "$mode" in
    revisit) ;;
    oneway) opts+=(--close-stop) ;;
    shuttle|moving-pass) mode=shuttle; opts+=(--shuttle --close-stop --moving-pass) ;;
    crossing-trial) mode=shuttle; opts+=(--shuttle --close-stop --moving-pass --crossing-trial) ;;
    close-shuttle) mode=shuttle; opts+=(--shuttle --close-stop) ;;
    legacy-shuttle) mode=shuttle; opts+=(--shuttle) ;;
    *) echo "请选择 oneway、revisit、moving-pass、crossing-trial、close-shuttle 或 legacy-shuttle" >&2; exit 2 ;;
esac
tag="inc_${mode}_$(date +%Y%m%d_%H%M%S_%6N)"
log=".runtime/logs/$tag.log"
echo "[$tag] Demo 1 空图启动，增量读图，日志 $log"
py=.venv-isaaclab/bin/python
"$py" -B scripts/demo/with_vlm_gateway.py "$tag" bash scripts/isaac_python.sh -B \
    scripts/demo/run_online_nav.py u5 "$tag" --scene revisit --samples 4 --budget 65 "${opts[@]}" \
    >"$log" 2>&1 || { echo "仿真中止，请检查 $log"; exit 1; }
exec 9>&-
# Kit may close successfully even when instruction parsing failed at startup.
if [[ ! -s outputs/runs/slam/$tag/raw.mp4 ]]; then
    echo "本局未产生录像，请检查 $log 和 outputs/runs/slam/$tag/result.json" >&2
    exit 1
fi
if [[ ${2:-} != --sim-only ]]; then bash scripts/demo/build_incremental.sh "$tag"; fi
