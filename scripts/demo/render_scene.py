"""Compose a scene acceptance sheet from recorded RGB views and offline A* paths."""
import argparse
from functools import lru_cache
import json
import math
from pathlib import Path

import yaml
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]
BG, PANEL, GRID, WALL = "#0b1520", "#142332", "#253b4b", "#526a7c"
TEXT, MUTED, AMBER = "#f4f8fb", "#afc3d2", "#ffc364"
TEAL, BLUE, GREEN, PINK = "#62e3c4", "#78baff", "#c1ed79", "#f8a9db"
SCENES = {
    "warehouse_revisit": (
        "01", "叉车换位与同车回访",
        (("entrance", "入口", "近处的蓝色运输小车"),
         ("first", "首站", "东侧蓝车 A 与叉车"),
         ("second", "第二站", "单独落地的料箱与双层料箱"),
         ("changed", "换位后", "叉车停在蓝车 B 旁，回访目标仍是 A"))),
    "warehouse_detour": (
        "02", "主通道封闭与侧通道绕行",
        (("entrance", "入口", "左侧空托盘与右侧载货托盘"),
         ("blocked", "封路", "叉车占用主通道"),
         ("second", "第二站", "上下叠放的两个料箱与单箱"),
         ("return", "返程", "叉车退回作业区，主通道恢复畅通"))),
}
ROUTES = {"first": ("首站", TEAL), "second": ("去程", BLUE),
          "detour": ("绕行", GREEN), "return": ("返程", PINK)}
LANDMARKS = {"east_cart": "车 A", "west_cart": "车 B", "stack_bottom": "双箱",
             "west_bin": "单箱", "single_bin": "单箱", "dispatch_right": "载货",
             "dispatch_left": "空托盘"}


@lru_cache(None)
def font(size, weight):
    return ImageFont.truetype(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc",
                              size, index=2)


def label(d, x, y, text, size, color=TEXT, weight="Medium", anchor="lm"):
    d.text((x, y), text, fill=color, font=font(size, weight), anchor=anchor)


# Work at twice the output resolution for the map only. World +Y points up.
X0, Y0, X1, Y1, SCALE = 0., -.45, 8.4, 12.5, 140


def pixel(point):
    x, y = point[:2]
    return round((x-X0)*SCALE), round((Y1-y)*SCALE)


def floorplan(path):
    meta = yaml.safe_load(path.read_text(encoding="utf-8"))
    ox, oy, yaw = meta["origin"]
    r = meta["resolution"]
    if yaw or r <= 0:
        raise ValueError("Expected an axis-aligned map with positive resolution")
    with Image.open(path.parent / meta["image"]) as pgm:
        box = ((X0-ox)/r, pgm.height-(Y1-oy)/r, (X1-ox)/r, pgm.height-(Y0-oy)/r)
        gray = pgm.convert("L").resize(pixel((X1, Y0)), Image.Resampling.NEAREST, box=box)
    if meta.get("negate", 0):
        gray = gray.point(lambda v: 255-v)
    occupied = gray.point(lambda v: 255 if v == 205 or (255-v)/255 >= meta["free_thresh"] else 0)
    image = Image.new("RGB", gray.size, "#10202e")
    d = ImageDraw.Draw(image)
    for x in range(1, math.ceil(X1)):
        d.line((pixel((x, Y0)), pixel((x, Y1))), GRID, 2)
    for y in range(math.ceil(Y0), math.ceil(Y1)):
        d.line((pixel((X0, y)), pixel((X1, y))), GRID, 2)
    image.paste(WALL, (0, 0, *gray.size), occupied)
    return image


def arrow(d, start, end, color):
    """Direction marker centred on an existing path segment."""
    x, y = ((a+b)/2 for a, b in zip(start, end))
    angle = math.atan2(end[1]-start[1], end[0]-start[0])
    u, v = math.cos(angle), math.sin(angle)
    d.polygon([(x+25*u, y+25*v), (x-18*u-20*v, y-18*v+20*u),
               (x-18*u+20*v, y-18*v-20*u)], color)


def forklift(d, crossing):
    initial, parked = crossing["waypoints"]
    length, width = crossing["size"][:2]
    detour = crossing["mode"] == "detour"
    for position, text in ((initial, "初始 / 复位" if detour else "初始"),
                           (parked, "封路" if detour else "停靠")):
        x, y = pixel(position)
        dx, dy = round(length*SCALE/2), round(width*SCALE/2)
        d.rounded_rectangle((x-dx, y-dy, x+dx, y+dy), 10, "#43382d", AMBER, 5)
        # Keep the centre of the main aisle clear for the overlaid paths.
        shift = 62 if detour and position == parked else 0
        label(d, x+shift, y, text, 38, AMBER, "Bold", "mm")
    a, b = pixel(initial), pixel(parked)
    if detour:
        # The footprints nearly touch. Put the motion symbol across their seam.
        x, y = (a[0]+b[0])//2, a[1]
        d.rounded_rectangle((x-32, y-26, x+32, y+26), 6, "#43382d")
        for s in (-1, 1):
            d.line([(x-22*s, y+7*s), (x+22*s, y+7*s), (x+12*s, y+17*s)], AMBER, 5)
    else:
        for x in range(b[0]+dx, a[0]-dx, 38):
            d.line((x, a[1], min(x+21, a[0]-dx), a[1]), AMBER, 7)
        arrow(d, a, b, AMBER)


def draw_map(config, routes):
    image = floorplan(ROOT / config["scene"]["map"])
    d = ImageDraw.Draw(image)
    crossing = config["forklift_crossing"]
    detour = crossing["mode"] == "detour"
    for prop in config["warehouse_props"]:
        if prop["id"] in LANDMARKS:
            x, y = pixel(prop["position"])
            label(d, x, y, LANDMARKS[prop["id"]], 36, TEXT, "Bold", "mm")
    forklift(d, crossing)
    for name, (_, color) in ROUTES.items():
        if name == "detour" and not detour:
            continue
        points = list(map(pixel, routes[name]))
        if len(points) < 2:
            raise ValueError(f"Missing acceptance path: {name}")
        d.line(points, BG, 21, joint="curve")
        d.line(points, color, 13, joint="curve")
        fraction = {"return": .62 if detour else .35, "second": .34 if detour else .6}
        i = round((len(points)-1) * fraction.get(name, .52))
        arrow(d, points[max(0, i-3)], points[min(len(points)-1, i+3)], color)

    first, second, last = config["validation"]["stations"]
    markers = [(config["scene"]["spawn"], "S"), (second, "2")]
    if first == last:
        markers.append((first, "1·3"))
    else:
        markers.extend(((first, "1"), (last, "3")))
    for point, text in markers:
        x, y = pixel(point)
        radius = 64 if len(text) > 1 else 41
        d.rounded_rectangle((x-radius, y-41, x+radius, y+41), 41,
                            TEAL if text == "S" else TEXT, BG, 6)
        label(d, x, y-2, text, 43, BG, "Bold", "mm")

    x, y = pixel((6.85, .02))
    d.line([(x, y-15), (x, y), (x+SCALE, y), (x+SCALE, y-15)], TEXT, 5)
    label(d, x+SCALE//2, y-40, "1 m", 36, TEXT, anchor="mm")
    return image.resize((image.width//2, image.height//2), Image.Resampling.LANCZOS)


def render(directory):
    result = json.loads((directory / "result.json").read_text(encoding="utf-8"))
    scene = result["scene"]
    number, title, views = SCENES[scene]
    config = result["config"]
    # Render the exact map from this run even after future layout changes.
    config["scene"]["map"] = str((directory / Path(config["scene"]["map"]).name).resolve())
    geometry = result["geometry"]
    if geometry["mode"] != config["forklift_crossing"]["mode"]:
        raise ValueError("Geometry and scene do not match")
    image = Image.new("RGB", (2048, 1200), BG)
    d = ImageDraw.Draw(image)
    d.rounded_rectangle((32, 27, 200, 77), 8, TEAL)
    label(d, 116, 51, f"场景验收 {number}", 26, BG, "Bold", "mm")
    label(d, 226, 50, title, 40, TEXT, "Bold")
    label(d, 2016, 52, "Isaac Sim   /   车载 RGB 视图   ·   640 × 480", 25, MUTED, anchor="rm")

    d.rounded_rectangle((32, 100, 691, 1167), 12, PANEL)
    label(d, 68, 129, "几何验收参考路径", 28, TEXT, "Bold")
    label(d, 656, 130, "非实走轨迹", 22, MUTED, anchor="rm")
    image.paste(draw_map(config, geometry["routes"]), (68, 164))
    label(d, 68, 1095, "S   起点", 21, TEAL)
    label(d, 222, 1095, "1 – 3   参考站点", 21)
    detour = geometry["mode"] == "detour"
    label(d, 656, 1095, "叉车往返" if detour else "叉车横穿", 21, AMBER, anchor="rm")
    keys = [name for name in ROUTES if name != "detour" or detour]
    for i, name in enumerate(keys):
        text, color = ROUTES[name]
        if name == "second" and detour:
            text = "主通道"
        x = 68 + i * (588 // len(keys))
        d.line((x, 1138, x+39, 1138), color, 6)
        label(d, x+53, 1137, text, 22)

    for i, (name, stage, caption) in enumerate(views):
        x, y = 716 + (i % 2)*660, 100 + (i // 2)*544
        with Image.open(directory / f"{name}.png") as rgb:
            if rgb.size != (640, 480):
                raise ValueError(f"Expected 640 × 480 RGB view: {name}.png")
            image.paste(rgb.convert("RGB"), (x, y))
        d.rectangle((x, y+480, x+639, y+523), PANEL)
        label(d, x+16, y+501, stage, 22, TEAL, "Bold")
        d.line((x+102, y+491, x+102, y+513), WALL, 2)
        label(d, x+120, y+501, caption, 22)
    output = directory / "preview.png"
    image.save(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Scene run directory containing result.json")
    print(render(parser.parse_args().directory))
