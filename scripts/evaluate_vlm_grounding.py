#!/usr/bin/env python3
"""使用 Isaac 自带 Python 离线评测共存测试的框→表面位置→接近候选。"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from perception.grounding import localize_bbox
from perception.rgbd import detect_and_localize, backproject
from perception.approach import ApproachMap


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    return intersection / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', required=True)
    args = parser.parse_args()
    folder = Path(args.run_dir)
    run = json.loads((folder / 'result.json').read_text())
    obs = np.load(run['capture']['observation_path'])
    rgb, depth, k, transform = (obs[key] for key in ('rgb', 'depth', 'intrinsics', 'map_from_optical'))
    config = yaml.safe_load((ROOT / 'configs/perception/color_baseline.yaml').read_text())
    reference = detect_and_localize(rgb, depth, k, transform, config)
    # 颜色基线仅用于独立框评测；不参与 VLM 区域深度筛选、定位与接近生成。
    grid = ApproachMap.load(ROOT / 'outputs/maps/wh_map.yaml', config['approach']['robot_radius_m'])
    vv, uu = np.mgrid[0:depth.shape[0]:4, 0:depth.shape[1]:4]
    z = depth[vv, uu]
    valid = np.isfinite(z) & (z > 0.1) & (z < 8)
    grid.add_observed_obstacles(backproject(np.column_stack((uu[valid], vv[valid])), z[valid], k, transform))
    truths = yaml.safe_load((ROOT / 'configs/scenes/warehouse_semantic.yaml').read_text())['semantic_targets']
    checks = []
    for case in run['cases']:
        name = case['name']
        if name == 'describe':
            continue
        item = {'name': name, 'ok': False}
        grounding = case.get('grounding')
        if name == 'missing_yellow':
            item.update(ok=bool(grounding and not grounding['found']), position=None, approach=None)
        elif grounding and grounding['found']:
            try:
                localization = localize_bbox(grounding['bbox_xyxy_pixels'], depth, k, transform)
                approach = grid.propose(localization['position'], obs['robot_pose'], config['approach']['standoff_m'])
                match = [d for d in reference if d['attributes']['color'] == name]
                overlap = None
                if len(match) == 1:
                    x, y, w, h = match[0]['bbox_xywh']
                    overlap = iou(grounding['bbox_xyxy_pixels'], [x, y, x + w, y + h])
                truth = next(t for t in truths if t['color'] == name)
                center, half = np.asarray(truth['center']), np.asarray(truth['size']) / 2
                p = np.asarray(localization['position'])
                outside = float(np.linalg.norm(p - np.clip(p, center - half, center + half)))
                surface_error = outside if outside > 0 else float(np.min(half - abs(p - center)))
                item.update(localization=localization, approach=approach, reference_bbox_iou=overlap,
                            surface_distance_error_m=surface_error,
                            ok=bool(overlap is not None and overlap >= 0.5 and surface_error <= 0.15 and approach))
            except ValueError as exc:
                item['error'] = str(exc)
        checks.append(item)
    report = {'ok': len(checks) == 4 and all(c['ok'] for c in checks), 'checks': checks,
              'reference': 'controlled color baseline boxes; scene AABB only for post-hoc surface error',
              'robot_actuation': False}
    (folder / 'grounding_evaluation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
