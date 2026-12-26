#!/usr/bin/env python3
"""Render P3 plan changes, measured motion and event times from one archived run."""
import argparse
import json
import math
from pathlib import Path

import yaml
from PIL import Image, ImageDraw

from render_scene import (ROOT, BG, PANEL, WALL, TEXT, MUTED, BLUE, TEAL, AMBER,
                          pixel, floorplan, label, arrow, SCALE)


RED = "#ff8275"
NAV = {"brake": "开始制动", "blocked": "确认持续受阻", "rerouted": "切换改道路径",
       "cleared": "确认通道恢复"}
TRUCK = {"crossing": "叉车驶入主道", "blocked": "叉车到达封路位",
         "side_entered": "机器人进入侧道", "reversing": "叉车开始撤离", "returned": "叉车复位"}


def length(points):
    return sum(math.dist(a[:2], b[:2]) for a, b in zip(points, points[1:]))


def channel(points, zones):
    """Classify the polyline at the midline of each independent evaluation region."""
    for name, (left, bottom, right, top) in zones.items():
        mid = (bottom+top)/2
        for a, b in zip(points, points[1:]):
            if a[1] == b[1] or not min(a[1], b[1]) <= mid <= max(a[1], b[1]):
                continue
            x = a[0] + (mid-a[1])*(b[0]-a[0])/(b[1]-a[1])
            if left <= x <= right:
                return name
    return "未过中线"


def stages(data, zones):
    """Use the plan IDs from the persistent blockage, even after earlier search legs."""
    plans = sorted((p for p in data["plans"] if len(p["points"]) >= 2), key=lambda p: p["sim_time"])
    trajectory = data["trajectory"]
    if any(b[0] < a[0] for a, b in zip(trajectory, trajectory[1:])):
        raise ValueError("Trajectory timestamps run backwards")
    events = sorted(data["events"], key=lambda e: e["sim_time"])
    blocked = next((e for e in events if e["event"] == "blocked"), None)
    reroute = next((e for e in events if e["event"] == "rerouted"), None)
    brake = next((e for e in events if e["event"] == "brake"), None)
    anchor = blocked or brake or reroute
    before = [p for p in plans if anchor and p["sim_time"] <= anchor["sim_time"]
              and p["id"] != (reroute or {}).get("plan_id")
              and p["leg"] == anchor.get("leg", p["leg"])]
    north = [p for p in plans if p["goal"][1] > p["points"][0][1]
             and channel(p["points"], zones) == "主通道"]
    original = next((p for p in plans if p["id"] == (blocked or {}).get("old_plan_id")), None)
    if original is None:
        original = before[-1] if before else next(iter(north or plans), None)
    if not original:
        return [(None, [])]*3
    # Use recorded plan identities. A missing reroute stays visibly absent.
    later = plans[plans.index(original)+1:]
    revised = None
    if reroute:
        revised = next((p for p in later if p["id"] == reroute.get("plan_id")), None)
        if revised is None:
            same = [p for p in later if p["leg"] == original["leg"] or
                    math.dist(p["goal"][:2], original["goal"][:2]) < .01]
            revised = min(same, key=lambda p: abs(p["sim_time"]-reroute["sim_time"]), default=None)
    home = next((p for p in later if p["leg"] != original["leg"]
                 and p["goal"][1] < zones["主通道"][1] and p["points"][0][1] > zones["主通道"][3]), None)
    split = revised["sim_time"] if revised else math.inf
    result = []
    for plan, lo, hi in ((original, -math.inf, split), (revised, split, math.inf),
                         (home, -math.inf, math.inf)):
        samples = [s for s in trajectory if plan and s[4] == plan["leg"] and lo <= s[0] < hi]
        result.append((plan, samples))
    return result


def dashes(d, points):
    """Draw a dashed centreline at constant spacing across unequal plan segments."""
    travelled = 0.
    for a, b in zip(points, points[1:]):
        dist = math.dist(a, b)
        if dist == 0:
            continue
        ux, uy = (b[0]-a[0])/dist, (b[1]-a[1])/dist
        for i in range(int(travelled//61), int((travelled+dist)//61)+1):
            pos = max(0., i*61-travelled)
            end = min(dist, i*61+40-travelled)
            if end > pos:
                d.line((a[0]+ux*pos, a[1]+uy*pos, a[0]+ux*end, a[1]+uy*end), BLUE, 32)
        travelled += dist


def map_view(base, plan, samples, obstacles):
    image = base.copy()
    d = ImageDraw.Draw(image)
    if plan:
        points = list(map(pixel, plan["points"]))
        dashes(d, points)
    if len(samples) >= 2:
        pts = [pixel(s[1:3]) for s in samples]
        d.line(pts, BG, 18, joint="curve")
        d.line(pts, TEAL, 11, joint="curve")
        total = length(pts)
        travelled = 0.
        for a, b in zip(pts, pts[1:]):
            travelled += math.dist(a, b)
            if total > 200 and travelled >= total*.54 and a != b:
                arrow(d, a, b, TEAL)
                break
    for point in obstacles:
        x, y = pixel(point)
        d.ellipse((x-10, y-10, x+10, y+10), RED)
    if plan:
        for pt, text in ((points[0], "起"), (pixel(plan["goal"]), "终")):
            x, y = pt
            d.ellipse((x-47, y-47, x+47, y+47), TEXT, BG, 6)
            label(d, x, y-3, text, 48, BG, "Bold", "mm")
    x, y = pixel((6.80, .1))
    d.line([(x, y-16), (x, y), (x+SCALE, y), (x+SCALE, y-16)], MUTED, 5)
    label(d, x+SCALE//2, y-50, "1 m", 43, MUTED, anchor="mm")
    if not plan:
        label(d, image.width//2, 115, "无规划记录", 59, MUTED, "Bold", "mm")
    return image.resize((452, 697), Image.Resampling.LANCZOS)


def evidence(data, selected):
    """Data shown under each map are independent of the route being rendered."""
    notes = ["", "", ""]
    blocked = next((e for e in data["events"] if e["event"] == "blocked"), {})
    cleared = next((e for e in data["events"] if e["event"] == "cleared"), {})
    if "samples" in blocked and "duration_s" in blocked:
        notes[0] = f'持续受阻 {blocked["duration_s"]:.2f} s   ·   {blocked["samples"]} 次观测'
    original, revised = selected[0][0], selected[1][0]
    if original and revised:
        delta = math.dist(original["goal"][:2], revised["goal"][:2])
        notes[1] = "改道前后目标位置相同" if delta < 1.e-6 else f"改道后目标位置偏移 {delta:.3f} m"
    if "observations" in cleared:
        notes[2] = f'连续 {cleared["observations"]} 次观测确认通畅'
    return notes


def panel(canvas, x, title, base, stage, obstacles, zones, note):
    d = ImageDraw.Draw(canvas)
    plan, samples = stage
    d.rounded_rectangle((x, 102, x+479, 963), 12, PANEL)
    label(d, x+16, 130, title, 28, TEXT, "Bold")
    if plan:
        label(d, x+464, 130, channel(plan["points"], zones), 25, BLUE, anchor="rm")
        source = {"Astar_fused": "融合栅格 A*"}.get(plan["source"], plan["source"])
        label(d, x+16, 167, f'#{plan["id"]}    {source}', 21, MUTED)
        label(d, x+464, 167, f'{plan["sim_time"]:.2f} s', 21, MUTED, anchor="rm")
    canvas.paste(map_view(base, plan, samples, obstacles), (x+14, 191))
    if note:
        label(d, x+36, 850, note, 21, TEXT)
    if plan:
        label(d, x+16, 924, f'规划 {length(plan["points"]):.2f} m', 23, BLUE)
        track = [s[1:3] for s in samples]
        trace = f"实走 {length(track):.2f} m" if track else "无轨迹记录"
        passed = channel(track, zones)
        if passed in zones:
            trace += f"  ·  {passed}"
        label(d, x+464, 924, trace, 23, TEAL, anchor="rm")


def timeline(d, data, truck):
    d.rounded_rectangle((1530, 102, 2065, 963), 12, PANEL)
    label(d, 1555, 137, "关键事件", 30, TEXT, "Bold")
    label(d, 2040, 137, "仿真时间", 22, MUTED, anchor="rm")
    rows = []
    for source, names, color, name in ((data, NAV, TEAL, "导航"), (truck, TRUCK, AMBER, "场景")):
        events = source.get("events", [])
        for i, event in enumerate(events):
            # Temporary holds are counted and marked separately in the speed plot.
            if (event["event"] == "brake" and i+1 < len(events)
                    and events[i+1]["event"] == "transient"):
                continue
            if event["event"] in names:
                rows.append((event["sim_time"], color, name, names[event["event"]]))
    rows.sort(key=lambda row: row[0])
    gap = min(66, 555/max(1, len(rows)-1))
    if rows:
        d.line((1569, 203, 1569, 203+gap*(len(rows)-1)), WALL, 3)
    for i, (time, color, name, event) in enumerate(rows):
        y = round(203+i*gap)
        d.ellipse((1560, y-9, 1578, y+9), color)
        label(d, 1593, y, name, 21, color)
        label(d, 1661, y, event, 24)
        label(d, 2040, y, f"{time:.2f} s", 24, color, anchor="rm")
    d.line((1556, 810, 2040, 810), WALL, 2)
    clearance = truck.get("min_clearance_m")
    for i, (key, value) in enumerate((
        ("动态障碍点", str(len(data.get("obstacles", [])))),
        ("叉车最小净空", f"{clearance:.3f} m" if clearance is not None else "无记录"),
        ("叉车接触报告", str(truck.get("contact_reports", "无记录"))),
    )):
        label(d, 1556, 843+i*45, key, 23, MUTED)
        label(d, 2040, 843+i*45, value, 24, TEXT, anchor="rm")


def speeds(d, data):
    samples = data["trajectory"]
    if len(samples) < 2 or samples[-1][0] <= samples[0][0]:
        return
    d.rounded_rectangle((30, 983, 2065, 1217), 12, PANEL)
    label(d, 54, 1015, "线速度指令   /   m/s", 25, TEXT, "Bold")
    count = sum(e["event"] == "transient" for e in data["events"])
    brakes = f"开始制动（含 {count} 次短暂制动）" if count else "开始制动"
    for x, name, color in ((450, brakes, AMBER), (894, "确认受阻、切换路径与通道恢复", BLUE)):
        d.line((x, 1004, x, 1025), color, 4)
        label(d, x+17, 1015, name, 21, MUTED)
    label(d, 2040, 1015, "仿真时间   /   s", 23, MUTED, anchor="rm")
    lo, hi = samples[0][0], samples[-1][0]
    low = min(0., min(s[5] for s in samples))
    high = max(.1, max(s[5] for s in samples))
    def xx(t):
        return round(142+1895*(t-lo)/(hi-lo))
    def yy(v):
        return round(1170-111*(v-low)/(high-low))
    for v in (low, (high+low)/2, high):
        d.line((142, yy(v), 2037, yy(v)), WALL, 1)
        label(d, 118, yy(v), f"{v:.2f}", 21, MUTED, anchor="rm")
    for i in range(11):
        t = lo+(hi-lo)*i/10
        label(d, xx(t), 1192, f"{t:.1f}", 20, MUTED, anchor="mm")
    for event in data["events"]:
        t = event["sim_time"]
        if event["event"] in NAV and lo <= t <= hi:
            d.line((xx(t), 1046, xx(t), 1170), AMBER if event["event"] == "brake" else BLUE, 3)
    # Commands are sampled only while the controller owns a goal. Do not draw
    # straight-line speed changes across unsampled waits or separate legs.
    for a, b in zip(samples, samples[1:]):
        if a[4] == b[4] and b[0]-a[0] < .25:
            d.line((xx(a[0]), yy(a[5]), xx(b[0]), yy(b[5])), TEAL, 4)


def render(path, output=None):
    report = json.loads(path.read_text(encoding="utf-8"))
    data, truck = report["detour"], report.get("forklift_crossing") or {}
    # The control probe excludes evaluation-only regions. Load those for plotting only.
    scene = yaml.safe_load((ROOT/"configs/scenes/demos/warehouse_detour.yaml").read_text())
    cfg = report.get("scene_config_snapshot") or scene
    zones = {"主通道": cfg.get("validation", scene["validation"])["main_zone"],
             "侧通道": cfg["forklift_crossing"]["side_zone"]}
    map_path = ROOT / cfg["scene"]["map"]
    archived = path.parent / map_path.name
    base = floorplan(archived if archived.exists() else map_path)
    canvas = Image.new("RGB", (2096, 1248), BG)
    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle((30, 26, 223, 77), 8, TEAL)
    label(d, 126, 50, "P3 改道验收", 27, BG, "Bold", "mm")
    label(d, 249, 50, "主通道封闭与恢复", 40, TEXT, "Bold")
    if "probe" in data:
        passed = sum(bool(s["stop"]["passed"]) for s in data["probe"]["stops"])
        label(d, 650, 51, f"到站停车  {passed}/2", 23, TEAL if passed == 2 else RED)
    # A successful navigation run alone does not establish the P3 acceptance result.
    score_path = path.with_name(path.stem+"_detour_check.json")
    if score_path.exists() and score_path.stat().st_mtime_ns >= path.stat().st_mtime_ns:
        checked = json.loads(score_path.read_text(encoding="utf-8"))
        if checked["tag"] != path.stem:
            raise ValueError("Independent score belongs to a different run")
        ok = checked["ok"]
        label(d, 844, 51, "独立验收通过" if ok else "独立验收未通过", 24, TEAL if ok else RED, "Bold")
        coast = checked["metrics"].get("brake_coast_m")
        drift = checked["metrics"].get("hold_displacement_m")
        if coast is not None:
            label(d, 1053, 33, f"制动滑移 {1000*coast:.2f} mm", 21, MUTED)
        if drift is not None:
            color = MUTED if checked["checks"]["stopped_before_replan"] else RED
            text = "停车后漂移" if coast is not None else "制动位移"
            label(d, 1053, 65 if coast is not None else 51, f"{text} {1000*drift:.2f} mm", 21, color)
    elif report.get("ok") is False:
        label(d, 844, 51, "本次任务未通过", 24, RED, "Bold")
    else:
        label(d, 844, 51, "未载入独立验收结果", 23, MUTED)
    for x, color, text in ((1350, BLUE, "规划路径"), (1580, TEAL, "里程计轨迹"), (1810, RED, "动态障碍点")):
        if color == RED:
            for k in (0, 18, 36):
                d.ellipse((x+k, 45, x+k+12, 57), color)
        else:
            d.line((x, 51, x+53, 51), color, 7)
            if color == BLUE:
                d.line((x+20, 51, x+32, 51), BG, 7)
        label(d, x+69, 50, text, 25)
    selected = stages(data, zones)
    notes = evidence(data, selected)
    for i, stage in enumerate(selected):
        title = ("01   初始规划", "02   改道规划", "03   返程规划")[i]
        panel(canvas, 30+i*500, title, base, stage, data.get("obstacles", []) if i == 1 else [], zones, notes[i])
    timeline(d, data, truck)
    speeds(d, data)
    output = output or path.with_name(path.stem+"_detour.png")
    canvas.save(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", help="Run JSON path or navigation run tag")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    path = Path(args.report)
    if not path.suffix:
        path = ROOT / "outputs/runs/navigation" / (args.report+".json")
    print(render(path, args.output))
