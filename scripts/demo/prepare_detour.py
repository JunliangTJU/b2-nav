"""Generate the independent P3 out-and-back navigation probe from a saved camera observation."""
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from brain import NavigationAgent
from vlm.openai_compatible import OpenAICompatibleClient, get_api_key
from perception.grounding import localize_bbox
from perception.rgbd import optical_to_map
from perception.approach import ApproachMap


def main():
    folder = ROOT/'outputs/runs/scenes/p1_detour_final'
    out = ROOT/'outputs/runs/detour'
    out.mkdir(exist_ok=True, parents=True)
    cfg = yaml.safe_load((ROOT/'configs/scenes/demos/warehouse_detour.yaml').read_text())
    cfg.pop('validation')
    camera = folder/'toward_second.png'
    record = dict(image=str(camera.relative_to(ROOT)),
                  image_sha256=hashlib.sha256(camera.read_bytes()).hexdigest(),
                  rgbd_sha256=hashlib.sha256(camera.with_suffix('.npz').read_bytes()).hexdigest())
    cache = out/'observation.json'
    def infer(payload, stage):
        if cache.exists():
            saved = json.loads(cache.read_text())
            if saved['prompt'] != payload['prompt'] or any(saved.get(k) != v for k, v in record.items()):
                raise ValueError('Unexpected cached observation')
            record.update(saved)
        else:
            client = OpenAICompatibleClient(
                get_api_key(), image_root=folder,
                base_url=os.environ.get('VLM_API_BASE_URL', 'https://api.openai.com/v1'))
            record.update(prompt=payload['prompt'], response=client.infer(payload, 60))
            cache.write_text(json.dumps(record, ensure_ascii=False, indent=2))
        return record['response']

    target = '对面货架尽头上下叠放的两个紫色料箱'
    with np.load(camera.with_suffix('.npz')) as arrays:
        depth, k, pose = arrays['depth'], arrays['intrinsics'], arrays['pose'].tolist()
    box = NavigationAgent(infer).ground(target, camera, *depth.shape[::-1], phase='initial')
    print('VLM', box)
    if not box['found']:
        raise RuntimeError('No visually confirmed destination for probe')
    transform = optical_to_map(pose, cfg['scene']['camera_mount'])
    point = localize_bbox(box['bbox_xyxy_pixels'], depth, k, transform, max_depth=12.)
    proposal = ApproachMap.load(ROOT/cfg['scene']['map'], .27).propose(point['position'], pose, .85)
    if not proposal:
        raise RuntimeError('No reachable destination')
    record.update(box=box, pose=pose, point=point, proposal=proposal)
    print(point, proposal)
    cache.write_text(json.dumps(record, ensure_ascii=False, indent=2))
    cfg['scene']['spawn'][:2] = pose[:2]
    cfg['scene']['initial_yaw_deg'] = float(np.degrees(pose[2]))
    (out/'probe.yaml').write_text(yaml.safe_dump(cfg, allow_unicode=True))
    print(*proposal['position'])


if __name__ == '__main__':
    main()
