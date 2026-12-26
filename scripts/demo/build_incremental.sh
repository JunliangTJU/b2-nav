#!/usr/bin/env bash
# Preserve failed runs as well as successful trials. Never replay into the live mission.
set -euo pipefail
cd -- "$(dirname -- "$0")/../.."
tag=${1:?需要环视标签}
[[ $tag =~ ^inc_(revisit|shuttle|oneway)_[0-9]{8}_[0-9]{6}_[0-9]{6}$ ]] || exit 2
dir=outputs/runs/slam/$tag
py=.venv-isaaclab/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
code=0
if [[ -s $dir/controls.jsonl && ! -f $dir/replay.json ]]; then
    "$py" -B scripts/demo/replay_policy.py "$dir/result.json" --output "$dir/replay.json" || code=1
fi
"$py" -B scripts/demo/check_online_mission.py "$tag" || code=1
if [[ -s $dir/staging.jsonl ]]; then
    "$py" -B scripts/demo/check_staging.py "$tag" --write || code=1
fi
"$py" -B scripts/demo/check_incremental.py "$tag" || code=1
if "$py" -B -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["args"].get("close_stop"))' "$dir/result.json"; then
    "$py" -B scripts/demo/encounter_report.py "$tag" || code=1
fi
if [[ -s $dir/raw.mp4 && -s $dir/incremental.jsonl && ! -e outputs/videos/$tag.mp4 ]]; then
    "$py" -B scripts/demo/render_incremental.py "$tag"
fi
if [[ -s $dir/encounter.json && -s outputs/videos/${tag}_decode.json && ! -e outputs/videos/${tag}_encounter.mp4 ]]; then
    "$py" -B scripts/demo/encounter_clip.py "$tag" || code=1
fi
if [[ -s $dir/bin_sweep.jsonl && -s $dir/encounter.json && -s outputs/videos/${tag}_decode.json && ! -e outputs/videos/${tag}_bin_sweep.mp4 ]]; then
    "$py" -B scripts/demo/encounter_clip.py "$tag" --bin-only || code=1
fi
if [[ -s outputs/videos/${tag}_encounter.json && ! -e outputs/videos/${tag}_pass.mp4 ]] &&
    "$py" -B -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1])).get("moving_pass",{}).get("passed"))' "outputs/videos/${tag}_encounter.json"; then
    "$py" -B scripts/demo/encounter_clip.py "$tag" --pass-only || code=1
fi
if [[ -s $dir/encounter.json && -s outputs/videos/${tag}_decode.json && ! -e outputs/videos/${tag}_yield.mp4 ]]; then
    "$py" -B scripts/demo/yield_slowmo.py "$tag" || code=1
fi
if [[ -s outputs/videos/${tag}_decode.json && ! -e outputs/videos/$tag.html ]]; then
    "$py" -B scripts/demo/incremental_gallery.py "$tag"
fi
exit "$code"
