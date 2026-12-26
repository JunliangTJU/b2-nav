#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$TASK_ROOT"
TASK_TAG="active_search_$(date +%Y%m%d_%H%M%S)"
# 只在地图尚未生成时构建，保留历史实验所用的地图。
if [[ ! -e outputs/maps/warehouse_search.yaml && ! -e outputs/maps/warehouse_search.pgm ]]; then
  python3 - <<'PYMAP'
from pathlib import Path
import yaml
from sim.warehouse_layout import write_static_layout_map
config = yaml.safe_load(Path('configs/scenes/warehouse_search.yaml').read_text())
write_static_layout_map(config, 'outputs/maps/wh_map.yaml', 'outputs/maps/warehouse_search.yaml')
PYMAP
fi
exec python3 scripts/run_language_navigation.py --active-search \
 --instruction '找到蓝色运输小车并靠近停下' \
 --scene-config configs/scenes/warehouse_search.yaml --map outputs/maps/warehouse_search.yaml \
 --tag "$TASK_TAG" --record "outputs/videos/$TASK_TAG.mp4" "$@"
