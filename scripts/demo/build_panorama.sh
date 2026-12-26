#!/usr/bin/env bash
# Preserve failed runs as well as successful trials. Never replay into the live mission.
set -euo pipefail
cd -- "$(dirname -- "$0")/../.."
tag=${1:?需要环视标签}
[[ $tag =~ ^pano_revisit_[0-9]{8}_[0-9]{6}_[0-9]{6}$ ]] || exit 2
dir=outputs/runs/slam/$tag
py=.venv-isaaclab/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
code=0
if [[ -s $dir/controls.jsonl && ! -f $dir/replay.json ]]; then
    "$py" -B scripts/demo/replay_policy.py "$dir/result.json" --output "$dir/replay.json" || code=1
fi
"$py" -B scripts/demo/check_online_mission.py "$tag" || code=1
"$py" -B scripts/demo/check_panorama.py "$tag" || code=1
if [[ -s $dir/raw.mp4 && -s $dir/panorama.jsonl && ! -e outputs/videos/$tag.mp4 ]]; then
    "$py" -B scripts/demo/render_panorama.py "$tag"
fi
if [[ -s outputs/videos/${tag}_decode.json && ! -e outputs/videos/$tag.html ]]; then
    "$py" -B scripts/demo/panorama_gallery.py "$tag"
fi
exit "$code"
