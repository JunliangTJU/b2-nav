#!/usr/bin/env python3
"""P5 三站验收图。汇总本局九帧停车证据、初识结果与实测通行事件。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import ImageDraw

if __package__:
    from .render_final_mission import BADGES, ROOT, RUNS, TRAFFIC, arguments, online, rows
    from .summarize_online_mission import sheet as recorded_sheet
else:
    from render_final_mission import BADGES, ROOT, RUNS, TRAFFIC, arguments, online, rows
    from summarize_online_mission import sheet as recorded_sheet


def sheet(folder):
    info = json.loads((folder/'result.json').read_text())
    with online.final_presentation():
        canvas = recorded_sheet(folder, badge=BADGES[info['scene']])
        events = []
        paths = {r['path_id']: r for r in rows(folder/'paths.jsonl')}
        for e in rows(folder/'events.jsonl'):
            if e['event'] in TRAFFIC:
                label = TRAFFIC[e['event']][0]
                events.append(f"{label} {e['sim_time']:.2f} s")
            elif e['event'] == 'accept':
                route = paths[e['path_id']]
                if route['source'] == 'live_detour_astar':
                    events.append(f"本局栅格 A* #{route['path_id']} 发布 {route['sim_time']:.2f} s")
        if events:
            d = ImageDraw.Draw(canvas)
            d.rectangle((29, 1443, 1520, 1499), fill=online.BG)
            online.line(d, 33, 1469, '    /    '.join(events), 1475, 21, online.BLUE)
        return canvas


if __name__ == '__main__':
    args = arguments(__doc__)
    dest = ROOT/'outputs/videos'/((args.name or args.tag+'_summary')+'.png')
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        file = Path(tmp)/dest.name
        sheet(RUNS/args.tag).save(file)
        dest.hardlink_to(file)
    print(dest)
