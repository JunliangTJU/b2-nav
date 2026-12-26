#!/usr/bin/env bash
# Offline verification of the two certified runs, even after changing project root.
set -euo pipefail
cd -- "$(dirname -- "$0")/../.."
unset VLM_API_KEY OPENAI_API_KEY DEEPSEEK_API_KEY
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
py=.venv-isaaclab/bin/python
for tag in "$@"; do
  [[ $tag =~ ^p4_(revisit|detour)_[0-9]{8}_[0-9]{6}_[0-9]{6}$ ]] || exit 2
  dir=outputs/runs/slam/$tag
  test -s "$dir/sync.json"
  test -s "$dir/timeline.jsonl"
  test -s "outputs/videos/p5_${tag#p4_}.mp4"
  test -s "outputs/videos/p5_${tag#p4_}_summary.png"
  bash scripts/demo/build_final.sh "$tag"
done
[[ $# -gt 0 ]] || exit 2
