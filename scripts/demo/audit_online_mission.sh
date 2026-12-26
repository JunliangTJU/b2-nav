#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/../.."
tag=${1:?请指定标签}
[[ $tag =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
dir=outputs/runs/slam/$tag
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
py=.venv-isaaclab/bin/python
if [[ -f $dir/replay.json ]]; then
    "$py" -B scripts/demo/replay_policy.py "$dir/result.json"
else
    "$py" -B scripts/demo/replay_policy.py "$dir/result.json" --output "$dir/replay.json"
fi
"$py" -B scripts/demo/check_online_mission.py "$tag"
if [[ ! -f outputs/videos/${tag}_summary.png ]]; then
    "$py" -B scripts/demo/summarize_online_mission.py "$tag"
fi
if [[ ! -f outputs/videos/$tag.mp4 ]]; then
    "$py" -B scripts/demo/render_online_mission.py "$tag"
fi
.runtime/media/bin/ffmpeg -nostdin -v error -xerror -i "outputs/videos/$tag.mp4" -f null -
