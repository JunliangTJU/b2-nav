#!/usr/bin/env bash
# Offline only. Accept an audited P4 tag and never replace existing artifacts.
set -euo pipefail
cd -- "$(dirname -- "$0")/../.."
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
py=.venv-isaaclab/bin/python
tag=${1:?请指定 P4 标签}
[[ $tag =~ ^p4_(revisit|detour)_[0-9]{8}_[0-9]{6}_[0-9]{6}$ ]] || exit 2
dir=outputs/runs/slam/$tag
stem="p5_${tag#p4_}"
video="outputs/videos/$stem.mp4"
policy=outputs/training/jetbot_ppo/v3_2700_temporal_deploy/exported/policy.pt
"$py" -B scripts/demo/replay_policy.py "$dir/result.json" --policy "$policy"
"$py" -B scripts/demo/check_online_mission.py "$tag"
"$py" -B scripts/demo/check_final_run.py "$tag"
if [[ ! -f outputs/videos/${stem}_summary.png ]]; then
    "$py" -B scripts/demo/summarize_final_mission.py "$tag" --name "${stem}_summary"
fi
if [[ ! -f $video ]]; then
    "$py" -B scripts/demo/render_final_mission.py "$tag" --name "$stem"
fi
"$py" -B scripts/demo/check_final_sync.py "$tag" --video "$video"
