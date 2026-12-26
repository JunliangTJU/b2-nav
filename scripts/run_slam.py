#!/usr/bin/env python3
"""
SLAM Toolbox 建图（实施文档 §7.3 步骤 1–2 / §12）

在仿真里驱动 JetBot 巡游一圈并用 SLAM Toolbox 建图，最后保存地图与位姿图。

用法：
    scripts/isaac_python.sh scripts/run_slam.py                     # Simple Room 方形巡游
    scripts/isaac_python.sh scripts/run_slam.py --side 1.5          # 指定方形边长
    scripts/isaac_python.sh scripts/run_slam.py --tag baseline      # 结果打标签

为什么用脚本巡游而不是手工遥控：
    后续要对比"纯轮式里程计"与"IMU 融合"两种条件下的建图质量，
    必须走**同一条轨迹**，否则差异里混进了轨迹不同的因素。

输出：
    outputs/maps/<tag>.pgm/.yaml      SLAM Toolbox 标准地图
    outputs/maps/<tag>.png            便于查看的 PNG 版本
    outputs/runs/slam/<tag>.json      地图统计与运行记录

架构（三者独立进程/线程）：
    slam_toolbox（子进程）  ← /scan + /tf ←  sim/ros2_bridge.py（本进程）
    /cmd_vel → 巡游控制器（本进程）
"""

import argparse
import json
import math
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
sys.path.insert(0, PROJECT_ROOT)
ROS_SUBPROCESS_SETUP = shlex.quote(os.path.join(PROJECT_ROOT, "scripts", "ros_subprocess.bash"))

SLAM_PARAMS = os.path.join(PROJECT_ROOT, "configs", "navigation", "slam_toolbox.yaml")


def norm(a):
    while a > math.pi:
        a -= 2 * math.pi
    while a < -math.pi:
        a += 2 * math.pi
    return a


class Patrol:
    """方形巡游：直行一段 → 转 90° → 重复 4 次。

    用里程计做闭环，与真实机器人一致（不接触仿真真值）。
    """

    def __init__(self, side_m=1.5, v=0.25, omega=0.6):
        self.side = side_m
        self.v = v
        self.omega = omega
        self.phase = "forward"
        self.leg = 0
        self._start = None
        self._yaw0 = None
        self.done = False
        self.stuck = False

    def step(self, odom, dt):
        """返回 (v, omega) 指令。"""
        if self.done:
            return 0.0, 0.0

        if self.phase == "forward":
            if self._start is None:
                self._start = (odom.x, odom.y)
            moved = math.hypot(odom.x - self._start[0], odom.y - self._start[1])
            if moved >= self.side:
                self.phase = "turn"
                self._yaw0 = odom.yaw
                return 0.0, 0.0
            return self.v, 0.0

        # turn
        turned = abs(norm(odom.yaw - self._yaw0))
        if turned >= math.pi / 2 - 0.02:
            self.leg += 1
            self._start = None
            if self.leg >= 4:
                self.done = True
                return 0.0, 0.0
            self.phase = "forward"
            return 0.0, 0.0
        return 0.0, self.omega


def launch_ekf(log_path):
    """以子进程启动 robot_localization EKF。"""
    cfg = os.path.join(PROJECT_ROOT, "configs", "navigation", "ekf.yaml")
    script = (
        f"source {ROS_SUBPROCESS_SETUP} && "
        "exec ros2 run robot_localization ekf_node "
        f"--ros-args --params-file {cfg}"
    )
    f = open(log_path, "w")
    p = subprocess.Popen(["bash", "-c", script], stdout=f, stderr=subprocess.STDOUT,
                         preexec_fn=os.setsid)
    return p, f


def launch_slam_toolbox(log_path):
    """以子进程启动 SLAM Toolbox。"""
    script = (
        f"source {ROS_SUBPROCESS_SETUP} && "
        "exec ros2 run slam_toolbox async_slam_toolbox_node "
        f"--ros-args --params-file {SLAM_PARAMS} "
        "--param use_sim_time:=true"
    )
    f = open(log_path, "w")
    p = subprocess.Popen(["bash", "-c", script], stdout=f, stderr=subprocess.STDOUT,
                         preexec_fn=os.setsid)
    return p, f


def wall_line_count(data, resolution, band_frac=0.45, n_rows=60, min_gap=3):
    """量化同一面墙被画成了几条线 —— 直接反映建图弥散。

    原理：真实墙体只有一面。若建图正确，地图左侧那片区域每行只有 **1 段**
    连续的占用格；里程计漂移会让同一面墙在不同圈次落在不同位置，
    地图上就叠出多条平行线（实测 baseline 在 x≈0、9、18、32 处各有一条，
    间隔约 9 格 = 0.45 m，即每圈漂移的累积量）。

    做法：在左侧 band_frac 区域内逐行统计占用"段"数（段间间隔 > min_gap 格
    才算断开），取各行中位数。

    Returns:
        (中位段数, 有效行数, 段位置示例)
        理想值 1.0；数值越大说明同一面墙被重复画了越多遍。
    """
    h, w = data.shape
    band = int(w * band_frac)
    counts = []
    sample_positions = None
    rows = np.linspace(int(h * 0.1), int(h * 0.9), n_rows).astype(int)
    for r in rows:
        line = data[r, :band]
        occ = np.where(line == 100)[0]
        if occ.size == 0:
            continue
        # 按间隔切段
        segs = 1
        for i in range(1, occ.size):
            if occ[i] - occ[i - 1] > min_gap:
                segs += 1
        counts.append(segs)
        if sample_positions is None:
            # 记录该行各段的起点，便于人工核对
            starts, cur = [int(occ[0])], int(occ[0])
            for i in range(1, occ.size):
                if occ[i] - occ[i - 1] > min_gap:
                    starts.append(int(occ[i]))
            sample_positions = starts
    if not counts:
        return None, 0, None
    return float(np.median(counts)), len(counts), sample_positions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", type=float, default=1.5, help="方形边长（米）")
    ap.add_argument("--tag", default="baseline", help="结果标签（baseline / fused 等）")
    ap.add_argument("--scene", default="room_debug")
    ap.add_argument("--fused", action="store_true",
                    help="启用 robot_localization EKF 融合 IMU 后再喂给 SLAM；"
                         "不加此参数则用纯轮式里程计（baseline）")
    ap.add_argument("--settle-s", type=float, default=8.0,
                    help="起步前等待 SLAM 初始化与首帧地图的秒数")
    args = ap.parse_args()

    maps_dir = os.path.join(PROJECT_ROOT, "outputs", "maps")
    runs_dir = os.path.join(PROJECT_ROOT, "outputs", "runs", "slam")
    os.makedirs(maps_dir, exist_ok=True)
    os.makedirs(runs_dir, exist_ok=True)

    import yaml

    with open(os.path.join(PROJECT_ROOT, "configs", "runtime_manifest.yaml"),
              encoding="utf-8") as f:
        manifest = yaml.safe_load(f)
    asset_root = manifest["simulation"]["asset_root"]
    scene_usd = asset_root + manifest["assets"]["scenes"][args.scene]["path"]

    print("[slam] 启动 Isaac Sim ...", flush=True)
    from isaacsim.simulation_app import SimulationApp

    app = SimulationApp({"headless": False})

    import omni.timeline
    from isaacsim.core.api import World
    from isaacsim.core.utils.stage import add_reference_to_stage

    from sim.imu import ImuIntegrator
    from sim.odometry import WheelOdometry
    from sim.robot_factory import RobotFactory
    from sim.ros2_bridge import Ros2Bridge
    from sim.sensor_setup import SensorRig

    world = World(stage_units_in_meters=1.0)
    add_reference_to_stage(usd_path=scene_usd, prim_path="/World/Environment")

    # 出生点：如果该场景有 configs/scenes/<id>.yaml，用它里面实测的净空点。
    # 仓库场景的原点 (0,0) 在货架里，用 jetbot.yaml 的默认出生点会卡死。
    spawn = None
    scfg_path = os.path.join(PROJECT_ROOT, "configs", "scenes",
                             f"{args.scene}.yaml")
    if os.path.isfile(scfg_path):
        with open(scfg_path, encoding="utf-8") as _f:
            _scfg = yaml.safe_load(_f)
        spawn = _scfg.get("scene", {}).get("spawn")
        if spawn:
            print(f"[slam] 出生点取自场景配置: {spawn}", flush=True)
    bot = RobotFactory.load(world, spawn_translate=spawn)
    world.reset()

    rig = SensorRig.attach(with_camera=False, with_lidar=True, with_imu=True,
                           sim_app=app, world=world)
    omni_timeline = omni.timeline.get_timeline_interface()
    omni_timeline.play()
    dt = world.get_physics_dt()

    odom = WheelOdometry(bot)
    imu = ImuIntegrator(rig.imu) if rig.imu is not None else None
    tp, tq = bot.art.get_world_pose()
    yaw0 = math.atan2(2 * (tq[0] * tq[3] + tq[1] * tq[2]),
                      1 - 2 * (tq[2] ** 2 + tq[3] ** 2))
    odom.reset(float(tp[0]), float(tp[1]), yaw0)
    if imu is not None:
        imu.reset(yaw0)

    # 融合模式：桥只发原始轮式里程计 /wheel/odom，不发 odom->base_link；
    # /odom 与 odom->base_link 交给 EKF，避免话题与 TF 冲突。
    bridge = Ros2Bridge(
        bot, rig, odom, imu,
        odom_topic="/wheel/odom" if args.fused else "/odom",
        publish_odom_tf=not args.fused,
        publish_static_tf=True,
    )

    ekf_proc = ekf_f = None
    if args.fused:
        print("[slam] 启动 robot_localization EKF 子进程 ...", flush=True)
        ekf_log = os.path.join(runs_dir, f"{args.tag}_ekf.log")
        ekf_proc, ekf_f = launch_ekf(ekf_log)
        time.sleep(5.0)

    print("[slam] 启动 SLAM Toolbox 子进程 ...", flush=True)
    slam_log = os.path.join(runs_dir, f"{args.tag}_slam_toolbox.log")
    slam_proc, slam_f = launch_slam_toolbox(slam_log)
    time.sleep(6.0)          # 等 SLAM 节点起来

    if slam_proc.poll() is not None:
        print(f"[slam] ❌ SLAM Toolbox 启动即退出，日志末尾：", flush=True)
        os.system(f"tail -20 {slam_log}")
        bridge.shutdown()
        app.close()
        return 1

    # ---------------------------------------------------------------- 监控
    import rclpy
    from nav_msgs.msg import OccupancyGrid
    from rclpy.node import Node
    from rclpy.qos import QoSDurabilityPolicy, QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy

    stats = {"map_msgs": 0, "last_map": None}

    class MapWatcher(Node):
        def __init__(self):
            super().__init__("map_watcher")
            qos = QoSProfile(depth=1,
                             reliability=QoSReliabilityPolicy.RELIABLE,
                             durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
                             history=QoSHistoryPolicy.KEEP_LAST)
            self.create_subscription(OccupancyGrid, "/map", self.cb, qos)

        def cb(self, msg):
            stats["map_msgs"] += 1
            stats["last_map"] = msg

    watcher = MapWatcher()

    print(f"[slam] 等待 SLAM 初始化 {args.settle_s:.0f} 秒 ...", flush=True)
    t_start = time.time()
    while time.time() - t_start < args.settle_s and app.is_running():
        world.step(render=True)
        sim_t = world.current_time
        odom.update(dt)
        if imu:
            imu.update(dt)
        bridge.publish(sim_t)
        rclpy.spin_once(watcher, timeout_sec=0.0)

    patrol = Patrol(side_m=args.side)
    print(f"[slam] 开始巡游：{args.side} m 方形 × 4 段", flush=True)

    t_start = time.time()
    last_report = t_start
    max_seconds = 300.0
    while app.is_running() and not patrol.done:
        world.step(render=True)
        sim_t = world.current_time
        odom.update(dt)
        if imu:
            imu.update(dt)
        bridge.publish(sim_t)
        rclpy.spin_once(watcher, timeout_sec=0.0)

        # 巡游控制器按里程计闭环
        v, w = patrol.step(odom, dt)
        bot.drive(v, w)

        now = time.time()
        if now - last_report >= 15.0:
            m = stats["last_map"]
            size = f"{m.info.width}×{m.info.height}" if m else "无"
            print(f"[slam] 巡游中 leg={patrol.leg} {patrol.phase}  "
                  f"里程计=({odom.x:+.2f},{odom.y:+.2f},{math.degrees(odom.yaw):+.0f}°)  "
                  f"地图={size} 已收={stats['map_msgs']}", flush=True)
            last_report = now
        if now - t_start > max_seconds:
            print(f"[slam] ⚠️ 超过 {max_seconds:.0f}s 仍未完成，强制结束巡游", flush=True)
            break

    bot.stop()
    print("[slam] 巡游结束，多跑 6 秒让 SLAM 收敛 ...", flush=True)
    t0 = time.time()
    while time.time() - t0 < 6.0 and app.is_running():
        world.step(render=True)
        sim_t = world.current_time
        odom.update(dt)
        if imu:
            imu.update(dt)
        bridge.publish(sim_t)
        rclpy.spin_once(watcher, timeout_sec=0.0)

    # ---------------------------------------------------------------- 存图
    print("[slam] 保存地图 ...", flush=True)
    from slam_toolbox.srv import SaveMap

    cli = watcher.create_client(SaveMap, "/slam_toolbox/save_map")
    ok_save = False
    if cli.wait_for_service(timeout_sec=10.0):
        req = SaveMap.Request()
        req.name.data = os.path.join(maps_dir, args.tag)
        fut = cli.call_async(req)
        rclpy.spin_until_future_complete(watcher, fut, timeout_sec=30.0)
        ok_save = fut.done() and fut.result() is not None
        print(f"[slam] save_map 服务返回: {ok_save}", flush=True)
    else:
        print("[slam] ⚠️ save_map 服务不可用", flush=True)

    # ---------------------------------------------------------------- 统计
    m = stats["last_map"]
    result = {"tag": args.tag, "side_m": args.side, "scene": args.scene,
              "fused": bool(args.fused),
              "map_messages": stats["map_msgs"], "saved": ok_save,
              "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
    if m is not None:
        data = np.array(m.data, dtype=np.int8).reshape(m.info.height, m.info.width)
        occ = int((data == 100).sum())
        free = int((data == 0).sum())
        unk = int((data == -1).sum())
        result["map"] = {
            "width": m.info.width, "height": m.info.height,
            "resolution": m.info.resolution,
            "origin": [m.info.origin.position.x, m.info.origin.position.y],
            "occupied": occ, "free": free, "unknown": unk,
            "extent_m": [m.info.width * m.info.resolution,
                         m.info.height * m.info.resolution],
        }
        print(f"[slam] 地图 {m.info.width}×{m.info.height} @ {m.info.resolution} m "
              f"= {m.info.width*m.info.resolution:.2f}×{m.info.height*m.info.resolution:.2f} m",
              flush=True)
        print(f"[slam] 占据 {occ}  空闲 {free}  未知 {unk}", flush=True)

        # 同一面墙被画成了几条线：用于对比不同里程计条件下的建图质量
        nlines, n_rows_used, starts = wall_line_count(data, m.info.resolution)
        if nlines is not None:
            result["wall_lines"] = nlines
            result["wall_rows_used"] = n_rows_used
            result["wall_line_starts_px"] = starts
            print(f"[slam] 同一面墙被画成 {nlines:.1f} 条线（{n_rows_used} 行采样，"
                  f"理想值 1.0）", flush=True)
            if starts:
                gap = (starts[-1] - starts[0]) * m.info.resolution
                print(f"[slam] 最外侧两条线间距 {gap:.3f} m"
                      f"（段起点像素 {starts}）", flush=True)
                result["wall_spread_m"] = gap
        result["occupied_cells"] = occ

        # 存 PNG 便于查看
        try:
            from PIL import Image

            img = np.full(data.shape, 127, dtype=np.uint8)
            img[data == 0] = 255      # 空闲=白
            img[data == 100] = 0      # 占据=黑
            png = os.path.join(maps_dir, f"{args.tag}.png")
            Image.fromarray(np.flipud(img)).save(png)
            print(f"[slam] PNG → {png}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[slam] PNG 保存失败: {e}", flush=True)
    else:
        result["map"] = None
        print("[slam] ⚠️ 未收到任何 /map 消息 —— SLAM 可能没跑起来", flush=True)

    with open(os.path.join(runs_dir, f"{args.tag}.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    # ---------------------------------------------------------------- 收尾
    slam_proc.send_signal(signal.SIGINT)
    try:
        slam_proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(os.getpgid(slam_proc.pid), signal.SIGKILL)
    slam_f.close()
    if ekf_proc is not None:
        ekf_proc.send_signal(signal.SIGINT)
        try:
            ekf_proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(os.getpgid(ekf_proc.pid), signal.SIGKILL)
        ekf_f.close()
    bridge.shutdown()
    app.close()

    print(f"[slam] 完成，tag={args.tag}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
