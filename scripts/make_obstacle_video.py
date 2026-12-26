#!/usr/bin/env python3
"""
仓库动态障碍演示视频（双视角，均为场景内真实渲染）。

用法：
    ~/isaacsim/python.sh scripts/make_obstacle_video.py
    ~/isaacsim/python.sh scripts/make_obstacle_video.py --headless
    ~/isaacsim/python.sh scripts/make_obstacle_video.py --seconds 60

画面（1280×480）：
    左 640×480  机器人第一视角 —— 停在通道口、朝通道方向
    右 640×480  **第三视角** —— 场景内一台悬在通道后上方的相机，
                俯视整条通道，能看到三个障碍物的实际三维运动

为什么用第二台相机而不是画示意图：
    示意图只能表达"位置正确"，表达不了障碍物与货架、地面之间的空间关系。
    真实第三视角能看出障碍物确实贴着地面走、大小与通道匹配。

无头模式（--headless）：
    Isaac 在 headless 下用 app.update() **不会驱动相机渲染产品**，RGB 永远是
    空数组。唯一能让相机出图的是 rep.orchestrator.step()，但它会**永久破坏
    RTX 激光管线**。本视频只用相机、不用激光，所以可以安全走这条路 ——
    这也正是 SensorRig.update() 在 sim_app=None 时的行为。
    ⚠️ 任何**同时需要相机和激光**的场合仍然必须带窗口运行。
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
import yaml

PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
sys.path.insert(0, PROJECT_ROOT)

SCENE_CFG = os.path.join(PROJECT_ROOT, "configs/scenes/warehouse_nav.yaml")

PANEL_W, PANEL_H = 640, 480
SURF = (18, 18, 17)
INK = (235, 235, 230)


# ---------------------------------------------------------------- 四元数工具
def _qmul(a, b):
    """四元数相乘 (w,x,y,z)。结果相当于先施加 b 再施加 a。"""
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)


def look_quat(pos, target):
    """构造"从 pos 看向 target"的四元数（camera_axes='world' 约定）。

    ⚠️ 该约定是 (+X 前, +Z 上)，且绕 +Y 转 φ 时 +X → (cosφ, 0, -sinφ)，
    即 **φ > 0 才是朝下看**，所以 φ = -pitch。
    这个符号写过反，导致相机一直朝上、画面全是天花板。
    """
    p = np.asarray(pos, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    f = t - p
    f = f / np.linalg.norm(f)
    yaw = math.atan2(f[1], f[0])
    pitch = math.asin(max(-1.0, min(1.0, f[2])))      # 朝下为负
    phi = -pitch                                       # φ>0 = 朝下
    qz = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
    qy = (math.cos(phi / 2), 0.0, math.sin(phi / 2), 0.0)
    return _qmul(qz, qy)


def make_camera(path, pos, target, res=(PANEL_W, PANEL_H), hz=30.0):
    """在场景里建一台相机并对准 target。"""
    import omni.usd
    from pxr import UsdGeom

    from isaacsim.sensors.camera import Camera

    st = omni.usd.get_context().get_stage()
    prim = st.GetPrimAtPath(path)
    if not prim or not prim.IsValid():
        UsdGeom.Camera.Define(st, path)

    cam = Camera(prim_path=path, resolution=res, frequency=hz)
    cam.initialize()

    # ⚠️ 必须显式设光学参数。新建的 UsdGeom.Camera prim 用的是 USD 默认
    # focalLength=50 / horizontalAperture=20.955，换算过来水平 FOV 只有
    # **约 24°**（长焦）。按机器人相机的 108.8° 去估算构图会完全错 ——
    # 实测同一个 0.8 m 障碍物在画面里大了约 10 倍，画面变成了局部特写。
    # 这里取水平 FOV ≈ 75°（第三人称的常用视角）：在 11 m 处能覆盖约 17 m 宽，
    # 两侧货架能同时入画。
    hap = 2.0955                       # 与机器人相机一致的孔径
    hfov = math.radians(75.0)
    cam.set_horizontal_aperture(hap)
    cam.set_focal_length(hap / (2.0 * math.tan(hfov / 2.0)))
    _f = cam.get_focal_length()
    _hf = math.degrees(cam.get_horizontal_fov())
    print(f"[vid] 第三视角光学: focal={_f:.3f} 水平FOV={_hf:.1f}°", flush=True)

    # 位姿必须在 initialize() 之后设（否则会被覆盖）
    q = look_quat(pos, target)
    cam.set_local_pose(translation=[float(v) for v in pos],
                       orientation=[float(v) for v in q],
                       camera_axes="world")
    return cam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/videos/warehouse_obstacles.mp4")
    ap.add_argument("--seconds", type=float, default=40.0)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--frames-per-out", type=int, default=2)
    ap.add_argument("--headless", action="store_true",
                    help="无头运行（只用相机，不启激光）")
    args = ap.parse_args()

    out_path = os.path.join(PROJECT_ROOT, args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if shutil.which("ffmpeg") is None:
        print("❌ 未找到 ffmpeg", flush=True)
        return 2

    cfg = yaml.safe_load(open(SCENE_CFG, encoding="utf-8"))
    sc = cfg["scene"]

    from isaacsim.simulation_app import SimulationApp

    app = SimulationApp({"headless": bool(args.headless)})
    print(f"[vid] 模式：{'headless（orchestrator 渲染）' if args.headless else '带窗口'}",
          flush=True)

    import omni.timeline
    from isaacsim.core.api import World
    from isaacsim.core.utils.stage import add_reference_to_stage

    from sim.dynamic_obstacle import KinematicObstacle
    from sim.robot_factory import RobotFactory
    from sim.sensor_setup import SensorRig

    with open(os.path.join(PROJECT_ROOT, "configs/runtime_manifest.yaml"),
              encoding="utf-8") as f:
        mf = yaml.safe_load(f)
    root = mf["simulation"]["asset_root"]
    scene = mf["assets"]["scenes"][sc["id"]]

    print("[vid] 加载仓库场景 ...", flush=True)
    world = World(stage_units_in_meters=1.0)
    add_reference_to_stage(usd_path=root + scene["path"],
                           prim_path="/World/Environment")
    bot = RobotFactory.load(world, spawn_translate=sc["spawn"])
    world.reset()

    # 只要相机，不要激光 —— 这是无头模式能成立的前提（见文件头说明）
    rig = SensorRig.attach(with_camera=True, with_lidar=False, with_imu=False,
                           sim_app=app, world=world)
    if rig.camera is None:
        print("❌ 机器人相机不可用", flush=True)
        app.close()
        return 2

    # ---- 第三视角相机：悬在通道后上方，俯视整条通道 ----
    # 通道 x∈[1,8]，行动区 y∈[0,12]。
    # ⚠️ 相机别放太高、别俯得太狠：第一版放在 (4,-3.5,6) 下俯 31°，
    # 几何上是对的（读回光轴与期望夹角 0.0°），但画面几乎被地板填满，
    # 看不出"通道"的空间感。放到 2.2 m 高、下俯约 10°，是正常的越肩视角：
    # 机器人 (4,0) 在前景、两侧货架在画框边缘、三个障碍物在中景。
    cam3_pos = (4.0, -5.0, 2.2)
    cam3_tgt = (4.0, 6.0, 0.3)
    cam3 = make_camera("/World/DemoCamThird", cam3_pos, cam3_tgt)
    print(f"[vid] 第三视角相机 {cam3_pos} → {cam3_tgt}", flush=True)

    def advance(n=1):
        """推进 n 个渲染帧。

        ⚠️ headless 下必须走 orchestrator（不给 sim_app）；
        带窗口时用 app.update()。两条路的差别见 SensorRig.update() 的说明。
        """
        if args.headless:
            rig.update(steps=n)                 # sim_app=None → orchestrator
        else:
            rig.update(steps=n, sim_app=app)

    omni.timeline.get_timeline_interface().play()
    print("[vid] 预热 ...", flush=True)
    advance(60)

    # 机器人摆在通道口、朝 +y（通道方向）
    rp, _ = bot.art.get_world_pose()
    bot.art.set_world_pose(
        position=np.array([float(rp[0]), float(rp[1]), float(rp[2])]),
        orientation=np.array([math.cos(math.pi / 4), 0, 0,
                              math.sin(math.pi / 4)]))
    for _ in range(40):
        world.step(render=False)
    advance(20)

    obstacles = []
    for i, oc in enumerate(cfg["dynamic_obstacles"]):
        ob = KinematicObstacle(
            prim_path=f"/World/DynamicObstacles/obs_{i}",
            size=oc["size"], waypoints=oc["waypoints"],
            speed_mps=oc["speed_mps"], floor_z=sc["floor_z"],
            dwell_s=oc.get("dwell_s", 0.0),
            initial_delay_s=oc.get("initial_delay_s", 0.0),
            loop=oc.get("loop", True), color=tuple(oc["color"]))
        _hex = "#{:02x}{:02x}{:02x}".format(
            *[int(round(float(v) * 255)) for v in oc["color"]])
        obstacles.append({"ob": ob, "cfg": oc, "color": _hex})
        print(f"[vid]   {oc['behavior']}: {oc['waypoints']} "
              f"@ {oc['speed_mps']} m/s", flush=True)

    from PIL import Image, ImageDraw, ImageFont

    CJK = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    LAT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

    def font(size):
        for p in (CJK, LAT):
            if os.path.isfile(p):
                try:
                    return ImageFont.truetype(p, size)
                except Exception:  # noqa: BLE001
                    continue
        return ImageFont.load_default()

    f_title, f_label = font(15), font(13)

    fw, fh = PANEL_W * 2, PANEL_H
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{fw}x{fh}",
         "-r", str(args.fps), "-i", "-",
         "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
         "-crf", "20", "-preset", "medium", out_path],
        stdin=subprocess.PIPE)

    dt = world.get_physics_dt()
    sim_t = 0.0
    n = 0
    t_wall = time.time()
    print(f"[vid] 录制 {args.seconds:.0f} s 仿真 ...", flush=True)

    blank = np.zeros((PANEL_H, PANEL_W, 3), dtype=np.uint8)
    blank[:] = SURF

    try:
        while sim_t < args.seconds:
            # advance() 内部已经推物理（app.update 或 orchestrator.step），
            # 这里不能再 world.step()，否则每帧走两步、障碍物相对机器人
            # 只有一半速度。
            sim_t += dt * args.frames_per_out
            for o in obstacles:
                o["ob"].update(sim_t)
            advance(args.frames_per_out)

            rgb1 = rig.get_rgb()
            rgb3 = cam3.get_rgb()
            if rgb1 is None or not rgb1.size:
                rgb1 = blank
            if rgb3 is None or not rgb3.size:
                rgb3 = blank

            frame = np.concatenate([rgb1, rgb3], axis=1)
            img = Image.fromarray(frame)
            dr = ImageDraw.Draw(img)

            dr.rectangle([0, 0, PANEL_W, 26], fill=(0, 0, 0))
            dr.rectangle([PANEL_W, 0, fw, 26], fill=(0, 0, 0))
            dr.text((10, 4), "机器人第一视角（朝通道）", font=f_title,
                    fill=(255, 255, 120))
            dr.text((PANEL_W + 10, 4), "第三视角（场景内相机，通道后上方俯视）",
                    font=f_title, fill=(255, 255, 120))

            dr.rectangle([0, PANEL_H - 64, 210, PANEL_H], fill=(0, 0, 0))
            dr.text((10, PANEL_H - 60), f"仿真 {sim_t:5.1f} s",
                    font=f_label, fill=INK)
            for i, o in enumerate(obstacles):
                yy = PANEL_H - 42 + i * 14
                dr.rectangle([10, yy + 3, 20, yy + 11], fill=o["color"])
                dr.text((26, yy - 1),
                        f"{o['cfg']['behavior']}  {o['cfg']['speed_mps']:.2f} m/s",
                        font=f_label, fill=INK)

            ff.stdin.write(np.asarray(img, dtype=np.uint8).tobytes())
            n += 1
            if n % 150 == 0:
                print(f"[vid]   {n} 帧  sim {sim_t:.1f}s", flush=True)
    except (BrokenPipeError, KeyboardInterrupt):
        pass
    finally:
        try:
            ff.stdin.close()
        except Exception:  # noqa: BLE001
            pass
        ff.wait()

    print(f"\n[vid] 完成 {n} 帧，仿真 {sim_t:.1f}s，"
          f"用时 {time.time()-t_wall:.0f}s", flush=True)
    if os.path.isfile(out_path):
        print(f"[vid] 输出 {out_path} "
              f"({os.path.getsize(out_path)/1e6:.1f} MB)", flush=True)
        rec = {"out": args.out, "frames": n, "fps": args.fps,
               "sim_seconds": sim_t, "scene": sc["id"],
               "headless": bool(args.headless),
               "cameras": ["robot_rgb", "demo_third_person"],
               "obstacles": [o["cfg"]["behavior"] for o in obstacles],
               "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
        rp3 = os.path.join(PROJECT_ROOT, "outputs/runs/videos")
        os.makedirs(rp3, exist_ok=True)
        with open(os.path.join(rp3, os.path.basename(out_path) + ".json"),
                  "w", encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False, indent=1)
    else:
        print("❌ 未生成视频", flush=True)

    app.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
