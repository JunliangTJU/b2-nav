#!/usr/bin/env bash
# 可选第一项为自定义指令，其余选项转发给语言导航入口。
set -euo pipefail
TASK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$TASK_ROOT"
TASK_TAG="complex_forklift_$(date +%Y%m%d_%H%M%S)"
INSTRUCTION='去叉车附近停下'
if [[ $# -gt 0 && "$1" != -* ]]; then
  INSTRUCTION="${1:-$INSTRUCTION}"
  shift
fi
exec python3 scripts/run_language_navigation.py \
  --instruction "$INSTRUCTION" \
  --scene-config configs/scenes/warehouse_complex.yaml \
  --map outputs/maps/warehouse_complex.yaml \
  --tag "$TASK_TAG" --record "outputs/videos/$TASK_TAG.mp4" "$@"
