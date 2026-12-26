#!/usr/bin/env python3
"""
演示视频：机器人巡游一圈，同时录第一视角与激光建图俯视图。

用法：
    ~/isaacsim/python.sh scripts/make_demo_video.py
    ~/isaacsim/python.sh scripts/make_demo_video.py --side 1.5 --out outputs/videos/demo.mp4

⚠️ 必须在**带窗口**模式下运行：headless 下相机不出图
   （见 sim/sensor_setup.py 的 update() 说明）。

画面构成（1120×480）：
    左 640×480  机器人相机第一视角（RGB）
    右 480×480  俯视图：累积的激光点云 + 里程计轨迹 + 当前位置

为什么不用屏幕录制：
    屏幕录制会受桌面窗口遮挡影响，不可重复。这里全部从引擎内取图，
    同一命令任何时候跑出来都一样。

为什么要用里程计而不是仿真真值来画轨迹：
    与真实机器人一致 —— 画出来的轨迹就是机器人**自己认为**走过的路径。
    它能和激光点云对齐得很好，正说明里程计精度足够（漂移率 0.18%）。
"""

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time

import numpy as np

PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
sys.path.insert(0, PROJECT_ROOT)

# 俯视图面板：480×480 px 覆盖 11×11 m，中心对准房间内部中心
MAP_PX = 480
MAP_HALF_M = 5.5
MAP_CX, MAP_CY = 0.0, 0.2
PPM = MAP_PX / (2.0 * MAP_HALF_M)      # 43.6 px/m

# 房间**内墙**实测范围（见 manifest: simple_room_interior_smaller_than_bounds）
ROOM_X = (-4.44, 4.46)
ROOM_Y = (-3.31, 4.84)

PANEL_W, PANEL_H = 640, 480


def world_to_px(x, y):
    """世界坐标 → 俯视图面板像素（行 0 在下方，故 y 翻转）。"""
    px = (x - MAP_CX) * PPM + MAP_PX / 2.0
    py = MAP_PX / 2.0 - (y - MAP_CY) * PPM
    return px, py


class SquarePatrol:
    """方形巡游：直行一段 → 原地转 90° → 重复。

    全程用里程计闭环，与 scripts/run_slam.py 的巡游一致，
    保证视频里的轨迹和 SLAM 基线是同一条。
    """

    def __init__(self, side=1.5, v=0.25, omega=0.6, legs=4):
        self.side = float(side)
        self.v = float(v)
        self.omega = float(omega)
        self.legs = int(legs)
        self.reset()

    def reset(self):
        self.leg = 0
        self.phase = "forward"
        self._x0 = self._y0 = 0.0
        self._yaw0 = 0.0
        self.done = False

    def step(self, x, y, yaw):
        """给当前里程计位姿，返回 (v, omega)。"""
        if self.done:
            return 0.0, 0.0
        if self.phase == "forward":
            d = math.hypot(x - self._x0, y - self._y0)
            if d >= self.side:
                self.phase = "turn"
                self._yaw0 = yaw
                return 0.0, self.omega
            return self.v, 0.0
        # turn
        if self.phase == "turn_enter":
            self.phase = "turn"
            self._yaw0 = yaw
        dy = abs((yaw - self._yaw0 + math.pi) % (2 * math.pi) - math.pi)
        if dy >= math.radians(90.0):
            self.leg += 1
            if self.leg >= self.legs:
                self.done = True
                return 0.0, 0.0
            self.phase = "forward"
            self._x0, self._y0 = x, y
            return self.v, 0.0
        return 0.0, self.omega


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/videos/demo_patrol.mp4")
    ap.add_argument("--side", type=float, default=1.5, help="方形边长 m")
    ap.add_argument("--legs", type=int, default=4, help="边数（4=方形）")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--frames-per-out", type=int, default=2, help="每几个仿真步出一帧")
    args = ap.parse_args()

    out_path = os.path.join(PROJECT_ROOT, args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp_dir = "/tmp/demo_frames"
    if os.path.isdir(tmp_dir):
        shutil.rmtree(tmp_dir)
    os.makedirs(tmp_dir)

    if shutil.which("ffmpeg") is None:
        print("❌ 未找到 ffmpeg。安装：sudo apt-get install -y ffmpeg", flush=True)
        return 2

    from isaacsim.simulation_app import SimulationApp

    app = SimulationApp({"headless": False})

    import omni.timeline
    import yaml
    from isaacsim.core.api import World
    from isaacsim.core.utils.stage import add_reference_to_stage

    from sim.odometry import WheelOdometry
    from sim.robot_factory import RobotFactory
    from sim.sensor_setup import SensorRig

    with open(os.path.join(PROJECT_ROOT, "configs/runtime_manifest.yaml"),
              encoding="utf-8") as f:
        mf = yaml.safe_load(f)
    root = mf["simulation"]["asset_root"]

    print("[video] 加载场景与机器人 ...", flush=True)
    world = World(stage_units_in_meters=1.0)
    add_reference_to_stage(
        usd_path=root + mf["assets"]["scenes"]["room_debug"]["path"],
        prim_path="/World/Environment")
    bot = RobotFactory.load(world)
    world.reset()

    rig = SensorRig.attach(with_camera=True, with_lidar=True, with_imu=False,
                           sim_app=app, world=world)
    if rig.camera is None:
        print("❌ 相机不可用，无法录制", flush=True)
        app.close()
        return 2

    odom = WheelOdometry(bot)
    omni.timeline.get_timeline_interface().play()

    print("[video] 预热（激光起转 + 机器人落稳）...", flush=True)
    rig.update(steps=260, sim_app=app)
    odom.reset(0.0, 0.0, 0.0)

    # ---- 俯视图累积缓冲 ----
    occ = np.zeros((MAP_PX, MAP_PX), dtype=np.uint8)
    track = []                      # 里程计轨迹（世界坐标）
    n_pts = 0


    patrol = SquarePatrol(side=args.side, legs=args.legs)

    # 中文字体：DejaVu 没有 CJK 字形，会渲染成方框。
    # NotoSansCJK 是系统已安装的，优先用；找不到再退回 DejaVu。
    from PIL import Image, ImageDraw, ImageFont

    _CJK = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    ]
    _LAT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

    def _font(size):
        for p in _CJK + [_LAT]:
            if os.path.isfile(p):
                try:
                    return ImageFont.truetype(p, size)
                except Exception:  # noqa: BLE001
                    continue
        return ImageFont.load_default()

    font = _font(16)
    font_s = _font(14)
    font_b = _font(20)

    # ---- 视频写入管道 ----
    fw, fh = PANEL_W + MAP_PX, PANEL_H
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error",
         "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{fw}x{fh}", "-r", str(args.fps), "-i", "-",
         "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
         "-crf", "20", "-preset", "medium", out_path],
        stdin=subprocess.PIPE)

    dt = world.get_physics_dt()
    sim_t = 0.0
    n_frames = 0
    t_wall0 = time.time()
    print(f"[video] 开始巡游：{args.legs} 段 × {args.side} m，"
          f"存到 {args.out}", flush=True)

    cooldown = -1        # 巡游结束后再多录一段，让画面停在完整地图上
    try:
        while cooldown < 0 or cooldown < args.fps * 2:
            if patrol.done:
                if cooldown < 0:
                    cooldown = 0
                    print(f"[video] 巡游完成，再录 2 秒定格", flush=True)
                cooldown += 1
            x, y, yaw = odom.pose
            v, w = patrol.step(x, y, yaw)
            bot.drive(v, w)

            for _ in range(args.frames_per_out):
                world.step(render=False)
                sim_t += dt
            rig.update(steps=1, sim_app=app)

            odom.update()

            # ---- 激光点落到世界图 ----
            #
            # ⚠️ 每个点必须用**测量它那一帧**的位姿变换，不能用一整圈的统一位姿。
            # 曾经按"攒满一圈再统一落图"来做，结果原地转弯时（0.6 rad/s × 1 s
            # 转 34°）整圈点被压到同一个位姿上，5 m 外的墙被甩出约 3 m，
            # 地图上出现放射状斜线。
            #
            # 单帧只含约 60°（10 Hz 旋转），逐帧用当帧位姿变换才是对的；
            # 代价是同一处会被重复写入（点更密），对可视化无影响。
            px, py, pyaw = odom.pose       # odom.update() 已在本帧调用过
            f = rig.get_scan()
            if f:
                r = f.get("range")
                az = f.get("azimuth")
                if r is not None and az is not None and len(r):
                    r = np.asarray(r, dtype=np.float64).reshape(-1)
                    az = np.asarray(az, dtype=np.float64).reshape(-1)
                    ok = np.isfinite(r) & (r > 0.1) & (r < 20.0)
                    for a, d in zip(az[ok], r[ok]):
                        ang = pyaw + float(a)
                        u, vv = world_to_px(px + d * math.cos(ang),
                                            py + d * math.sin(ang))
                        iu, iv = int(round(u)), int(round(vv))
                        if 0 <= iu < MAP_PX and 0 <= iv < MAP_PX:
                            if occ[iv, iu] != 255:
                                n_pts += 1
                            occ[iv, iu] = 255

            if not track or math.hypot(px - track[-1][0], py - track[-1][1]) > 0.02:
                track.append((px, py))

            # ---- 合成画面 ----
            rgb = rig.get_rgb()
            if rgb is None or not rgb.size:
                rgb = np.zeros((PANEL_H, PANEL_W, 3), dtype=np.uint8)

            m = np.zeros((MAP_PX, MAP_PX, 3), dtype=np.uint8)
            m[..., 0] = m[..., 1] = m[..., 2] = 18          # 底色
            # 房间内墙参考框（浅灰），便于对比点云是否贴合真实几何
            for wx0, wy0, wx1, wy1 in (
                (ROOM_X[0], ROOM_Y[0], ROOM_X[1], ROOM_Y[0]),
                (ROOM_X[0], ROOM_Y[1], ROOM_X[1], ROOM_Y[1]),
                (ROOM_X[0], ROOM_Y[0], ROOM_X[0], ROOM_Y[1]),
                (ROOM_X[1], ROOM_Y[0], ROOM_X[1], ROOM_Y[1]),
            ):
                n = max(2, int(math.hypot((wx1 - wx0) * PPM, (wy1 - wy0) * PPM)))
                for t in np.linspace(0, 1, n):
                    u, vv = world_to_px(wx0 + (wx1 - wx0) * t, wy0 + (wy1 - wy0) * t)
                    iu, iv = int(round(u)), int(round(vv))
                    if 0 <= iu < MAP_PX and 0 <= iv < MAP_PX:
                        m[iv, iu] = (55, 55, 55)
            # 累积点云（绿）
            ys, xs = np.nonzero(occ)
            m[ys, xs] = (60, 230, 90)
            # 轨迹（橙）
            for i in range(1, len(track)):
                u0, v0 = world_to_px(*track[i - 1])
                u1, v1 = world_to_px(*track[i])
                n = max(2, int(math.hypot(u1 - u0, v1 - v0)) + 1)
                for t in np.linspace(0, 1, n):
                    iu = int(round(u0 + (u1 - u0) * t))
                    iv = int(round(v0 + (v1 - v0) * t))
                    if 0 <= iu < MAP_PX and 0 <= iv < MAP_PX:
                        m[iv, iu] = (255, 150, 40)
            # 机器人当前位置（箭头）
            cu, cv = world_to_px(px, py)
            for ln, ang in ((14, 0.0), (-8, 2.6), (-8, -2.6)):
                a = pyaw + math.pi + ang
                for t in np.linspace(0, 1, max(2, abs(int(ln)))):
                    iu = int(round(cu + ln * t * math.cos(a)))
                    iv = int(round(cv - ln * t * math.sin(a)))
                    if 0 <= iu < MAP_PX and 0 <= iv < MAP_PX:
                        m[iv, iu] = (255, 255, 255)

            frame = np.concatenate([rgb, m], axis=1)
            img = Image.fromarray(frame)
            dr = ImageDraw.Draw(img)

            if patrol.done:
                phase = "巡游完成"
            elif patrol.phase == "forward":
                phase = f"直行  第 {patrol.leg + 1}/{patrol.legs} 段"
            else:
                phase = f"原地转弯  第 {patrol.leg + 1}/{patrol.legs} 段"

            # 顶部标题条（压暗底衬，保证任何画面上都看得清）
            dr.rectangle([0, 0, PANEL_W, 28], fill=(0, 0, 0))
            dr.rectangle([PANEL_W, 0, fw, 28], fill=(0, 0, 0))
            dr.text((10, 4), f"机器人第一视角 RGB-D   仿真 {sim_t:5.1f} s",
                    font=font, fill=(255, 255, 80))
            dr.text((PANEL_W + 10, 4), "激光建图俯视图（轮式里程计轨迹）",
                    font=font, fill=(255, 255, 80))

            # 左panel 角标：阶段
            dr.rectangle([0, PANEL_H - 28, PANEL_W, PANEL_H], fill=(0, 0, 0))
            dr.text((10, PANEL_H - 25), f"{phase}   已走路程 {odom.path_length:.2f} m",
                    font=font, fill=(120, 230, 255))

            # 右panel 角标：位姿与统计
            dr.rectangle([PANEL_W, MAP_PX - 52, fw, MAP_PX], fill=(0, 0, 0))
            dr.text((PANEL_W + 10, MAP_PX - 50),
                    f"里程计位姿  x={px:+.2f}  y={py:+.2f}  "
                    f"yaw={math.degrees(pyaw):+6.1f}°",
                    font=font_s, fill=(200, 200, 200))
            dr.text((PANEL_W + 10, MAP_PX - 31),
                    f"激光点 {n_pts}   灰框=房间内墙真值   "
                    f"绿=激光  橙=轨迹",
                    font=font_s, fill=(200, 200, 200))

            ff.stdin.write(np.asarray(img, dtype=np.uint8).tobytes())
            n_frames += 1

            if n_frames % 100 == 0:
                print(f"[video]   {n_frames} 帧  sim {sim_t:.1f}s  "
                      f"位姿 ({px:+.2f},{py:+.2f})  激光点 {n_pts}", flush=True)

    except (BrokenPipeError, KeyboardInterrupt):
        pass
    finally:
        bot.stop()
        try:
            ff.stdin.close()
        except Exception:  # noqa: BLE001
            pass
        ff.wait()

    wall = time.time() - t_wall0
    print(f"\n[video] 完成：{n_frames} 帧，仿真 {sim_t:.1f}s，"
          f"用时 {wall:.0f}s", flush=True)
    print(f"[video] 激光点 {n_pts}，轨迹点 {len(track)}", flush=True)
    if os.path.isfile(out_path):
        mb = os.path.getsize(out_path) / 1e6
        print(f"[video] 输出 {out_path}  ({mb:.1f} MB)", flush=True)
        rec = {"out": args.out, "frames": n_frames, "fps": args.fps,
               "sim_seconds": sim_t, "wall_seconds": wall,
               "lidar_points": n_pts, "track_points": len(track),
               "side_m": args.side, "legs": args.legs,
               "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
        rp = os.path.join(PROJECT_ROOT, "outputs/runs/videos")
        os.makedirs(rp, exist_ok=True)
        with open(os.path.join(rp, os.path.basename(out_path) + ".json"),
                  "w", encoding="utf-8") as fh:
            json.dump(rec, fh, ensure_ascii=False, indent=1)
    else:
        print("❌ 未生成视频", flush=True)

    app.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
