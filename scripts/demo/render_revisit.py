#!/usr/bin/env python3
"""Offline P2 visual comparison. All boxes and decisions come from the archived observations."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

from render_scene import ROOT, BG, PANEL, TEAL, AMBER, TEXT, MUTED, font, label


RUNS = ROOT / "outputs/runs"
RED = "#ff9382"
COLUMNS = (("initial", "首站关系"), ("wrong", "换位后的干扰车"),
           ("both", "两车同框"), ("verify", "原车近景复核"))
REASONS = {
    "INSUFFICIENT_DEPTH": "深度不足", "INVALID_HEIGHT": "高度异常",
    "INSUFFICIENT_APPEARANCE": "外观证据不足", "NO_FORKLIFT_EVIDENCE": "缺少叉车证据",
    "NOT_BESIDE_FORKLIFT": "与叉车距离不符", "AMBIGUOUS": "无法唯一确定",
    "APPEARANCE_MISMATCH": "外观不符", "POSITION_MISMATCH": "位置不符",
}


def mark(d, item, text, color):
    """Pixel boxes have exclusive right and bottom edges in the detector crops."""
    x, y, r, b = map(round, item["vlm_grounding"]["bbox_xyxy_pixels"])
    if not (0 <= x < r <= 640 and 0 <= y < b <= 480):
        raise ValueError("Invalid detector box")
    d.rectangle((x, y, r-1, b-1), outline=color, width=4)
    width = round(d.textlength(text, font=font(22, "Bold"))) + 20
    left = max(0, min(640-width, (x+r-width)//2))
    top = y-38 if y >= 38 else min(b+2, 444)
    d.rounded_rectangle((left, top, left+width-1, top+35), 5, color)
    label(d, left+width//2, top+17, text, 22, BG, "Bold", "mm")


def detail(item):
    """Show the comparison logged for this exact candidate, never a scene truth distance."""
    if "forklift_distance_m" in item:
        return f'与叉车相距 {item["forklift_distance_m"]:.2f} m'
    if "memory_match" in item:
        return f'位置差 {item["memory_match"]["distance_m"]:.2f} m'
    return REASONS.get(item["reason"], "无位置差记录")


def panel(folder, observations, key, title):
    if len(observations) != 3:
        raise ValueError(f"Expected three observations for {key}")
    obs = observations[-1]
    with Image.open(folder / obs["image"]) as image:
        if image.size != (640, 480):
            raise ValueError("Expected 640 × 480 camera frames")
        view = image.convert("RGB")
    draw = ImageDraw.Draw(view)
    for truck in obs["forklifts"]:
        mark(draw, truck, "叉车", AMBER)
    carts = obs["candidates"]
    if len(carts) > 2:
        raise ValueError("Two-cart comparison expects at most two detections")
    ranked = len(carts) == 2 and all("median_depth_m" in c for c in carts)
    if ranked:
        carts = sorted(carts, key=lambda c: c["median_depth_m"])
    caption = []
    for i, cart in enumerate(carts):
        ok = cart["reason"] == "ACCEPT"
        color = TEAL if ok else RED
        decision = "选中" if ok else "未选"
        name = ("近车", "远车")[i] if ranked else decision
        mark(draw, cart, name, color)
        if ranked:
            caption.append((f"{name}{decision}   {detail(cart)}", color))
        else:
            match = cart.get("memory_match")
            reason = REASONS.get(cart["reason"], decision) if match else decision
            if match and not match["position_ok"] and not match["appearance_ok"]:
                reason = "位置和外观均不符"
            elif match and ok:
                reason = "位置和外观均匹配"
            caption.append((f"{reason}   ·   {detail(cart)}", color))
    if not caption:
        caption.append(("未检出蓝车", RED))

    card = Image.new("RGB", (640, 582), PANEL)
    card.paste(view)
    d = ImageDraw.Draw(card)
    label(d, 18, 507, title, 28, TEXT, "Bold")
    count = sum(o["decision"] == "ACCEPT" for o in observations)
    label(d, 622, 507, f'帧 {obs["rendering_frame"]}     选中 {count}/3', 22, MUTED, anchor="rm")
    for i, (text, color) in enumerate(caption):
        size = 22 if len(caption) == 2 else 25
        label(d, 18 if i == 0 else 622, 552, text, size, color, "Medium", "lm" if i == 0 else "rm")
    return card


def render(folder, tags):
    canvas = Image.new("RGB", (2680, 1520), BG)
    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle((30, 26, 231, 85), 8, TEAL)
    label(d, 130, 54, "P2 视觉验收", 30, BG, "Bold", "mm")
    label(d, 264, 53, "叉车换位后的蓝车复认", 46, TEXT, "Bold")
    for x, color, name in ((2000, TEAL, "选中蓝车"), (2240, RED, "未选蓝车"), (2480, AMBER, "叉车")):
        d.rectangle((x, 43, x+28, 68), outline=color, width=4)
        label(d, x+44, 54, name, 28)
    for row, tag in enumerate(tags):
        scene = RUNS / "scenes" / tag
        capture = json.loads((scene / "result.json").read_text())
        report = json.loads((folder / tag / "report.json").read_text())
        if report["source"] != tag or capture["swapped"] != report["swapped"]:
            raise ValueError(f"Report and capture disagree for {tag}")
        if capture["swapped"] != bool(row):
            raise ValueError("Expected original placement first, swapped placement second")
        y = 178 + row*674
        label(d, 30, y-39, ("原摆放", "互换摆放")[row], 32, TEAL, "Bold")
        label(d, 214, y-38, ("叉车从东侧驶向西侧", "叉车从西侧驶向东侧")[row], 26, TEXT)
        label(d, 2650, y-38, tag, 24, MUTED, anchor="rm")
        for index, (key, title) in enumerate(COLUMNS):
            logs = report["observations"][key]
            if [(o["image"], o["rendering_frame"]) for o in logs] != [
                    (o["image"], o["rendering_frame"]) for o in capture["groups"][key]]:
                raise ValueError(f"Report does not match captured frames for {tag}/{key}")
            canvas.paste(panel(scene, logs, key, title), (30+index*660, y))
    label(d, 30, 1477, "位置差为候选车与首站记忆在地图平面上的距离。近车、远车按当前画面的前景深度区分。", 24, MUTED)
    label(d, 2650, 1477, "受控机位分组展示   /   每组三帧，图示第三帧", 24, MUTED, anchor="rm")
    output = folder / "comparison.png"
    canvas.save(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=RUNS / "revisit/p2")
    parser.add_argument("--tags", nargs=2, default=["p2_revisit_01", "p2_revisit_swap_01"])
    args = parser.parse_args()
    print(render(args.folder, args.tags))
