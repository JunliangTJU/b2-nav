"""Compose an Isaac Sim camera replay with SLAM grids available at each capture."""
import argparse
from bisect import bisect_right
from dataclasses import dataclass
import json
import math
import subprocess

import numpy as np
from PIL import Image, ImageDraw

if __package__:
    from .render_scene import ROOT, BG, PANEL, GRID, TEXT, MUTED, TEAL, BLUE, AMBER, label
else:
    from render_scene import ROOT, BG, PANEL, GRID, TEXT, MUTED, TEAL, BLUE, AMBER, label

FF = ROOT / '.runtime/media/bin/ffmpeg'
W, H = 1920, 1080
UNKNOWN, FREE, WALL, ECHO = '#0f1d2b', '#436d89', '#eff5fc', '#ff9983'
LOCAL = (812, 832)
FULL = (388, 354)


def text(d, x, y, msg, sz=22, fg=TEXT, align='lm', weight='Medium'):
    label(d, x, y, msg, sz, fg, weight, align)


@dataclass
class View:
    """The robot starts facing +X. Show +X up and +Y left at both scales."""
    size: tuple
    center: tuple
    ppm: float

    def point(self, p):
        return (round(self.size[0] * .5 - (p[1] - self.center[1]) * self.ppm),
                round(self.size[1] * .5 - (p[0] - self.center[0]) * self.ppm))

    def background(self, grid, origin, resolution, lattice=False):
        result = Image.new('RGB', self.size, UNKNOWN)
        if grid is not None:
            height, width = grid.shape
            x, y = origin[:2]
            left, top = self.point((x + resolution * width, y + resolution * height))
            right, bottom = self.point(origin)
            # A ROS row starts at the smallest Y. Transverse also turns +X upward.
            cells = np.where(grid < 0, 0, np.where(grid >= 50, 2, 1)).astype(np.uint8)
            pixels = Image.fromarray(cells)
            pixels.putpalette(bytes.fromhex(''.join(c[1:] for c in [UNKNOWN, FREE, WALL])))
            tile = pixels.transpose(Image.Transpose.TRANSVERSE).resize(
                (right - left, bottom - top), Image.Resampling.NEAREST)
            result.paste(tile, (left, top))
        if lattice:
            d = ImageDraw.Draw(result, 'RGBA')
            u, v = self.point((0., 0.))
            for r in np.arange(u % self.ppm, self.size[0], self.ppm):
                d.line((r, 0, r, self.size[1]), (192, 216, 250, 28))
            for r in np.arange(v % self.ppm, self.size[1], self.ppm):
                d.line((0, r, self.size[0], r), (192, 216, 250, 28))
        return result

    def annotate(self, bg, track, pose, mini=False):
        layer = bg.copy()
        d = ImageDraw.Draw(layer)
        if len(track) > 1:
            line = [self.point(p) for p in track]
            d.line(line, BG, width=4 if mini else 9)
            d.line(line, TEAL, width=2 if mini else 5)
        if track and not mini:
            u, v = self.point(track[0])
            d.ellipse((u-7, v-7, u+7, v+7), TEAL, BG, 2)
        if pose is not None:
            u, v = self.point(pose)
            if mini:
                d.ellipse((u-5, v-5, u+5, v+5), AMBER, BG, 2)
            else:
                heading = pose[2]
                for r, color in [(25, BG), (21, AMBER)]:
                    d.polygon([(u - radius*math.sin(heading + delta),
                                v - radius*math.cos(heading + delta))
                               for delta, radius in [(0., r), (2.42, r*.88),
                                                     (math.pi, r*.42), (-2.42, r*.88)]], color)
        return layer


def cameras(canvas, raw):
    rgb = Image.frombytes('RGB', (1280, 480), raw)
    for i, title in enumerate(['车载视角', '跟随视角']):
        y = 88 + i * 492
        canvas.paste(rgb.crop((640*i, 0, 640*i+640, 480)), (20, y))
        d = ImageDraw.Draw(canvas, 'RGBA')
        d.rounded_rectangle((34, y + 14, 157, y + 56), 7, (8, 20, 30, 215))
        text(d, 95, y+34, title, 21, TEXT, 'mm')


def template(scene, scans):
    canvas = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle((20, 18, 178, 69), 7, TEAL)
    text(d, 99, 43, 'U1   /   SLAM', 23, BG, 'mm', 'Bold')
    text(d, 201, 41, '未知环境在线建图', 34, TEXT, 'lm', 'Bold')
    text(d, 511, 44, scene, 23, MUTED)
    text(d, 1295, 43, '激光雷达   +   轮式里程计', 21, MUTED, 'rm')
    text(d, 1596, 43, '仿真时间', 21, MUTED)
    d.rectangle((680, 88, 1491, 1059), PANEL)
    d.rectangle((1512, 88, 1899, 1059), PANEL)
    text(d, 707, 122, '局部占据地图', 26)
    text(d, 1465, 122, '向上为起始朝向    /    网格 1 m', 20, MUTED, 'rm')
    text(d, 1535, 122, '全图', 26)
    for i, (color, title) in enumerate([(FREE, '空闲'), (WALL,'占据'), (UNKNOWN,'未知'),
                                         (ECHO, '激光回波'), (TEAL, '轨迹'), (AMBER, '朝向')]):
        x = 712 + i * (126 if scans else 153)
        if not scans and i == 3:
            continue
        if not scans and i > 3:
            x -= 153
        d.rounded_rectangle((x, 1016, x+17, 1033), 3, color, MUTED if color == UNKNOWN else None)
        text(d, x+27, 1024, title, 19)
    text(d, 1535, 552, '已知面积', 22, MUTED)
    text(d, 1876, 552, 'm²', 21, MUTED, 'rm')
    d.line((1535, 777, 1876, 777), GRID, 2)
    return canvas


def history(d, samples, elapsed):
    """A step plot of known area, with no interpolation of later map versions."""
    area = samples[-1][1]
    text(d, 1533, 604, f'{area:.1f}', 47, TEAL, weight='Bold')
    scale = max(1, max(s[1] for s in samples))
    duration = max(1, elapsed)
    for y in (650, 688, 726):
        d.line((1535, y, 1876, y), GRID)
    points = [(1535, 726)]
    for t, value in samples:
        u = 1535 + round(341 * t / duration)
        v = 726 - round(76 * value / scale)
        points.extend([(u, points[-1][1]), (u, v)])
    points.append((1876, points[-1][1]))
    d.polygon(points + [(1876, 726)], '#194447')
    d.line(points, TEAL, 3)
    d.ellipse((1871, points[-1][1]-5, 1881, points[-1][1]+5), TEAL)
    text(d, 1535, 750, '开始', 17, MUTED)
    text(d, 1876, 750, f'{elapsed:.1f} s', 17, MUTED, 'rm')


def views(grid, origin, resolution, center):
    if grid is None:
        full = View(FULL, center, 16.)
    else:
        height, width = grid.shape
        midpoint = (origin[0]+width*resolution/2, origin[1]+height*resolution/2)
        scale = min((FULL[0]-20)/(height*resolution), (FULL[1]-20)/(width*resolution))
        full = View(FULL, midpoint, scale)
    local = View(LOCAL, center, 64.)
    return [(view, view.background(grid, origin, resolution, view is local)) for view in (local, full)]


def encode(source, target, fps, frames, *, size=(W, H)):
    target.parent.mkdir(parents=True, exist_ok=True)
    decoder = [FF, '-v', 'error', '-xerror', '-nostdin', '-i', source, '-f', 'rawvideo',
               '-pix_fmt', 'rgb24', '-']
    encoder = [FF, '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
               '-s', f'{size[0]}x{size[1]}', '-r', str(fps), '-i', '-', '-an', '-c:v', 'libx264',
               '-preset', 'veryfast', '-threads', '4', '-crf', '17', '-pix_fmt', 'yuv420p',
               '-movflags', '+faststart', target]
    with subprocess.Popen(decoder, stdout=subprocess.PIPE) as reader, \
            subprocess.Popen(encoder, stdin=subprocess.PIPE) as writer:
        image = None
        for image in frames(reader.stdout):
            if image.size != size or image.mode != 'RGB':
                raise ValueError('Unexpected output dimensions or pixel format')
            writer.stdin.write(image.tobytes())
        if image is None:
            raise ValueError('Empty camera timeline')
        if reader.stdout.read(1):
            raise ValueError('Camera video is longer than the capture timeline')
        image.save(target.with_suffix('.png'))
    if reader.returncode or writer.returncode:
        raise RuntimeError('Video decoding or encoding failed')
    print(target)


class Replay:
    """Incremental replay. All overlays and the sparkline use only recorded history."""
    def __init__(self, scene, start, scans):
        self.layout = template(scene, scans)
        self.start = start
        self.center = (4., 0.)
        self.series = [(0., 0.)]
        self.path = []
        self.version = None
        self.received = -math.inf
        self.grid = None
        self.origin = (0., 0.)
        self.resolution = .05
        self.maps = views(self.grid, self.origin, self.resolution, self.center)

    def update(self, version, received, grid, origin, resolution):
        if received < self.received:
            raise ValueError('Non-monotonic map timeline')
        if len(origin) >= 3 and abs(origin[2]) > 1e-6:
            raise ValueError('Expected axis-aligned OccupancyGrid')
        self.version, self.grid, self.received = version, grid, received
        self.origin, self.resolution = origin, resolution
        area = np.count_nonzero(grid >= 0) * resolution ** 2
        self.series.append((max(0., received-self.start), area))
        self.maps = views(grid, origin, resolution, self.center)

    def frame(self, raw, t, pose, distance, stage, pairs, echoes=None, laser_pose=None):
        canvas = self.layout.copy()
        cameras(canvas, raw)
        d = ImageDraw.Draw(canvas)
        text(d, 1894, 42, f'{t:.2f} s', 28, TEXT, 'rm')
        text(d, 1450, 43, stage, 24, AMBER, 'mm')
        if pose is not None:
            if not self.path or math.dist(pose[:2], self.path[-1][:2]) > .01:
                self.path.append(pose)
            if max(abs(x-y) for x,y in zip(pose, self.center)) > 4.75:
                self.center = tuple(round(x) for x in pose[:2])
                self.maps = views(self.grid, self.origin, self.resolution, self.center)
        for i, (view, bg) in enumerate(self.maps):
            tile = view.annotate(bg, self.path, pose, mini=i)
            if not i and echoes and pose is not None and laser_pose is not None:
                td = ImageDraw.Draw(tile)
                rx, ry, angle = laser_pose
                c, s = math.cos(angle), math.sin(angle)
                for x, y in echoes:
                    u, v = view.point((rx + x*c - y*s, ry + x*s + y*c))
                    td.ellipse((u-2, v-2, u+2, v+2), ECHO)
            canvas.paste(tile, ((680, 157), (1512, 157))[i])
        if pose is None:
            note = '等待首张地图' if self.version is None else '等待定位'
            d.rounded_rectangle((961, 531, 1211, 603), 9, PANEL)
            text(d, 1086, 567, note, 28, MUTED, 'mm')
        version = '未发布' if self.version is None else f'地图 #{self.version}'
        text(d, 1876, 122, version, 22, BLUE, 'rm')
        history(d, self.series, t - self.start)
        position = f'({pose[0]:.2f}, {pose[1]:.2f})' if pose is not None else '等待定位'
        yaw = f'{math.degrees(pose[2]):+.1f}°' if pose is not None else '—'
        rows = [('本地坐标  /  m', position), ('车头方向', yaw),
                ('累计里程', f'{distance:.2f} m'), *pairs]
        for i, (key, val) in enumerate(rows):
            y = 813 + i*52
            text(d, 1535, y, key, 21, MUTED)
            text(d, 1876, y, val, 23, TEXT, 'rm')
        return canvas


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def compose(stream, folder, scene, frames, snapshots):
    replay = Replay(scene, frames[0]['sim_time'], any('scan_xy' in f for f in frames))
    phases = {'scan': '初始扫描', 'outbound': '向前建图', 'turn': '原地转向',
              'inbound': '返程建图', 'finish': '停车复扫', 'stop': '停车',
              'wait': '等待定位', 'settle': '停车复扫', 'ready': '建图准备'}
    tf = rows(folder/'tf.jsonl') if (folder/'tf.jsonl').is_file() else frames
    pose_times = [row['sim_time'] for row in tf]
    index = 0
    last = None
    distance = 0.
    for frame in frames:
        t = frame['sim_time']
        current = frame['map_id']
        while replay.version != current:
            if index >= len(snapshots):
                raise ValueError(f'Missing map {current!r} at {t}s')
            meta = snapshots[index]
            if meta['sim_time'] > t + 1e-7:
                raise ValueError('Frame references a map received in the future')
            grid = np.load(folder / meta['file'], allow_pickle=False)
            replay.update(meta['map_id'], meta['sim_time'], grid, meta['origin'], meta['resolution'])
            index += 1
        odom = frame['odom_pose']
        if last is not None:
            distance += math.dist(last[:2], odom[:2])
        last = odom
        raw = stream.read(1280*480*3)
        if len(raw) != 1280*480*3:
            raise ValueError(f'Unexpected end of camera stream at {t}s')
        stage = phases.get(frame['phase'], '在线建图')
        if frame.get('interlock') and frame['phase'] != 'scan':
            stage = {'laser': '等待扫描', 'localization': '定位暂停',
                     'obstacle': '障碍停车'}.get(frame['interlock'], '停车等待')
        if frame.get('tf_loss_test'):
            stage = '定位中断测试'
        # Scan stamp is at the end of a 10 Hz revolution. Anchor hits at its
        # midpoint and suppress stale scans or missing localization samples.
        stamp = frame.get('scan_time')
        laser_pose = None
        if stamp is not None and 0 <= t - stamp <= .35:
            k = bisect_right(pose_times, stamp - .05) - 1
            if k >= 0:
                laser_pose = tf[k]['map_pose']
        pairs = [('地图分辨率', f'{100*replay.resolution:.1f} cm' if current is not None else '—'),
                 ('地图栅格', '—' if current is None else f'{replay.grid.shape[1]} × {replay.grid.shape[0]}')]
        yield replay.frame(raw, t, frame['map_pose'], distance, stage, pairs, frame.get('scan_xy'), laser_pose)


def progression(output, folder, scene, frames, snapshots):
    """Three stills at one common scale, after the time-aligned movie is complete."""
    valid = [i for i, f in enumerate(frames) if f['map_id'] is not None and f['map_pose'] is not None]
    if len(valid) < 3:
        return
    first, last = valid[0], valid[-1]
    middle = valid[len(valid)//3:2*len(valid)//3]
    farthest = max(middle, key=lambda i: math.dist(frames[first]['map_pose'][:2],
                                                   frames[i]['map_pose'][:2]))
    by_id = {s['map_id']: s for s in snapshots}
    samples, lo, hi = [], np.full(2, np.inf), np.full(2, -np.inf)
    for idx in (first, farthest, last):
        meta = by_id[frames[idx]['map_id']]
        grid = np.load(folder / meta['file'], allow_pickle=False)
        origin = np.array(meta['origin'][:2])
        lo = np.minimum(lo, origin)
        hi = np.maximum(hi, origin + meta['resolution'] * np.array(grid.shape[::-1]))
        samples.append((idx, grid, meta))
    view = View((570, 570), (lo+hi)*.5, 548. / max(hi-lo))
    canvas = Image.new('RGB', (1800, 816), BG)
    d = ImageDraw.Draw(canvas)
    text(d, 28, 47, 'SLAM 地图变化', 34, TEXT, weight='Bold')
    text(d, 305, 49, scene, 23, MUTED)
    text(d, 882, 49, '相同比例', 22, MUTED)
    for j, (color, legend) in enumerate([(FREE, '空闲'), (WALL, '占据'), (UNKNOWN, '未知'),
                                          (TEAL, '轨迹'), (AMBER, '朝向')]):
        u = 1062 + j*151
        d.rectangle((u, 40, u+18, 58), color, MUTED if color == UNKNOWN else None)
        text(d, u+28, 49, legend)
    for j, (idx, grid, meta) in enumerate(samples):
        x = 25 + 590*j
        frame = frames[idx]
        d.rectangle((x, 93, x+569, 791), PANEL)
        bg = view.background(grid, meta['origin'], meta['resolution'])
        path = [frames[k]['map_pose'] for k in valid if k <= idx]
        canvas.paste(view.annotate(bg, path, frame['map_pose']), (x, 158))
        text(d, x+21, 124, ['首次定位', '途中', '最后定位'][j], 24)
        text(d, x+549, 124, f"仿真 {frame['sim_time']:.2f} s", 22, MUTED, 'rm')
        area = np.count_nonzero(grid >= 0) * meta['resolution']**2
        text(d, x+21, 758, f"地图 #{meta['map_id']}", 21, BLUE)
        text(d, x+549, 758, f"已知面积  {area:.1f} m²", 24, TEAL, 'rm')
    canvas.save(output)


def render(tag, scene):
    folder = ROOT / 'outputs/runs/slam' / tag
    frames = rows(folder / 'frames.jsonl')
    snapshots = rows(folder / 'maps.jsonl')
    if not frames or not snapshots:
        raise ValueError('Camera frames and SLAM grids required')
    source = folder / 'raw.mp4'
    fps = subprocess.check_output([FF.with_name('ffprobe'), '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=r_frame_rate', '-of', 'csv=p=0', source], text=True).strip()
    cases = {'revisit': '场景 01    /    蓝车与料箱', 'detour': '场景 02    /    主侧通道'}
    result = folder / 'result.json'
    if scene is None and result.is_file():
        scene = json.loads(result.read_text())['scene']
    scene = cases.get(scene or next((s for s in cases if s in tag), None), '仓库场景')
    target = ROOT / 'outputs/videos' / (tag + '.mp4')
    encode(source, target, fps, lambda stream: compose(stream, folder, scene, frames, snapshots))
    progression(target.with_name(tag + "_progression.png"), folder, scene, frames, snapshots)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--scene', choices=['revisit', 'detour'])
    args = parser.parse_args()
    if not args.tag.replace('_', '').replace('-', '').isalnum():
        parser.error('Invalid run tag')
    render(args.tag, args.scene)
