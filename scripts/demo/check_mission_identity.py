"""Offline contrast test, using only each trial's own images and scored identity."""
import argparse
import json
from pathlib import Path
import re
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from perception.instances import REVISIT_M, TRIM_CONTRAST_DELTA, _compare
from scripts.demo.replay_mission_vision import replay_row


def compare(tag):
    if not re.fullmatch('u[45]_[0-9_]+',tag):
        raise ValueError('标签格式错误')
    directory = ROOT/'outputs/runs/slam'/tag
    score = json.loads((directory/'u5_check.json').read_text())
    if not (score['ok'] and score['scene']=='revisit' and score['tag']==tag):
        raise ValueError('需要同车任务的 U5 验收证据')
    images = ROOT/'outputs/runs/navigation'/f'{tag}_semantic'
    cfg = yaml.safe_load((ROOT/'configs/scenes/demos/warehouse_revisit.yaml').read_text())
    rows = [json.loads(s) for s in (directory/'vision.jsonl').read_text().splitlines()]
    ref = json.loads((directory/'instance_1.json').read_text())
    final = json.loads((directory/'instance_3.json').read_text())
    ids = final['rendering_frames']
    seen = {}
    negative = []
    for row in rows:
        if row.get('kind') not in ('beside','revisit'):
            continue
        if not replay_row(row,images,cfg['scene']['camera_mount']):
            raise ValueError('蓝车原始观测重放失败')
        n = row['rendering_frame']
        for c in row['candidates']:
            if not c.get('appearance'):
                continue
            if n in ids and c['reason']=='ACCEPT':
                seen[n] = _compare(c,ref,REVISIT_M)
            elif row['step']==1 and c['reason'] in ('NO_FORKLIFT_EVIDENCE','NOT_BESIDE_FORKLIFT') and (
                    sum(x*x for x in row['pose'][:2])<.01):
                # Separate appearance decision; never replace coordinates, images or references.
                negative.append(dict(frame=n,**_compare(c,ref,REVISIT_M)))
    ok = bool(negative and all(not c['appearance_ok'] for c in negative)
              and len(seen)==6 and list(seen)==ids and all(
              m['appearance_ok'] and m['position_ok'] for m in seen.values()))
    return dict(tag=tag,ok=ok,swapped=score['metrics']['swapped'],
                cart=score['metrics']['stations'][0]['targets'][0],
                reference=ref['appearance'],rejected_at_entry=negative,revisit=seen)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('original')
    p.add_argument('swapped',nargs='?')
    p.add_argument('--output',type=Path)
    args = p.parse_args()
    reports = [compare(args.original)]
    ok = reports[0]['ok'] and not reports[0]['swapped']
    if args.swapped:
        reports.append(compare(args.swapped))
        ok = ok and reports[1]['ok'] and reports[1]['swapped'] and reports[0]['cart']!=reports[1]['cart']
    result = dict(ok=ok,offline=True,trim_threshold=TRIM_CONTRAST_DELTA,position_limit_m=REVISIT_M,
                  trials=reports)
    payload = json.dumps(result,indent=2,allow_nan=False)
    if args.output:
        with args.output.open('x',encoding='utf8') as stream:
            stream.write(payload+'\n')
    print(payload)
    sys.exit(0 if ok else 1)
