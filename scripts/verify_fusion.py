#!/usr/bin/env python3
"""
融合验证：真值 vs 轮式里程计 vs EKF 融合（实施文档 §2.1 / §10.4）

在同一时刻采集三个量并对比，回答一个具体问题：
    robot_localization 的 EKF 融合 IMU 之后，偏航估计是否真的比纯轮式里程计好？

为什么必须同时采集：
    ros2 topic echo 逐条采样间隔可达数秒，机器人在动时读数完全不可比
    （实测过 wheel -40.9° / fused -6.3° / TF -12.6° 三个互相矛盾的结果）。

用法：
    scripts/isaac_python.sh scripts/verify_fusion.py
    scripts/isaac_python.sh scripts/verify_fusion.py --motion spin|square
"""

import argparse
import json
import math
import os
import shlex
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

EKF_CFG = os.path.join(PROJECT_ROOT, "configs", "navigation", "ekf.yaml")


def norm(a):
    while a > math.pi:
        a -= 2 * math.pi
    while a < -math.pi:
        a += 2 * math.pi
    return a


def quat_z_to_yaw(z, w):
    return 2.0 * math.atan2(z, w)


def unwrap(seq):
    """把绕回的角度序列解绕成单调累积值。

    旋转超过 ±180° 后原始角度会绕回，直接相减得到的是跳变
    （实测因此算出 -13012 的荒谬尺度因子）。必须逐点解绕后再比较增量。
    """
    out = [seq[0]]
    for v in seq[1:]:
        out.append(out[-1] + norm(v - out[-1]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--motion", choices=["spin", "square"], default="spin")
    ap.add_argument("--seconds", type=float, default=6.0)
    args = ap.parse_args()

    out_dir = os.path.join(PROJECT_ROOT, "outputs", "runs", "fusion")
    os.makedirs(out_dir, exist_ok=True)

    print("[fuse] 启动 Isaac Sim ...", flush=True)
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
    RobotFactory.add_ground()
    bot = RobotFactory.load(world)
    world.reset()

    rig = SensorRig.attach(with_camera=False, with_lidar=False, with_imu=True,
                           sim_app=app, world=world)
    omni.timeline.get_timeline_interface().play()
    dt = world.get_physics_dt()

    odom = WheelOdometry(bot)
    imu = ImuIntegrator(rig.imu)
    tp, tq = bot.art.get_world_pose()
    yaw0 = math.atan2(2 * (tq[0] * tq[3] + tq[1] * tq[2]),
                      1 - 2 * (tq[2] ** 2 + tq[3] ** 2))
    odom.reset(float(tp[0]), float(tp[1]), yaw0)
    imu.reset(yaw0)

    bridge = Ros2Bridge(bot, rig, odom, imu,
                        odom_topic="/wheel/odom", publish_odom_tf=False)

    # EKF 子进程
    print("[fuse] 启动 EKF ...", flush=True)
    logp = os.path.join(out_dir, "ekf.log")
    ekf_f = open(logp, "w")
    ekf_proc = subprocess.Popen(
        ["bash", "-c",
         f"source {ROS_SUBPROCESS_SETUP} && "
         f"exec ros2 run robot_localization ekf_node --ros-args --params-file {EKF_CFG}"],
        stdout=ekf_f, stderr=subprocess.STDOUT, preexec_fn=os.setsid)

    # 订阅 EKF 输出
    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.node import Node

    latest = {"fused": None}

    class Sub(Node):
        def __init__(self):
            super().__init__("fusion_watcher")
            self.create_subscription(Odometry, "/odometry/filtered",
                                     self.cb, 10)

        def cb(self, msg):
            latest["fused"] = (msg.pose.pose.position.x,
                               msg.pose.pose.position.y,
                               quat_z_to_yaw(msg.pose.pose.orientation.z,
                                             msg.pose.pose.orientation.w))

    sub = Sub()

    def truth():
        p, q = bot.art.get_world_pose()
        return (float(p[0]), float(p[1]),
                math.atan2(2 * (q[0] * q[3] + q[1] * q[2]),
                           1 - 2 * (q[2] ** 2 + q[3] ** 2)))

    print("[fuse] 等待 EKF 收敛 10 秒 ...", flush=True)
    t0 = time.time()
    while time.time() - t0 < 10.0 and app.is_running():
        world.step(render=True)
        odom.update(dt)
        imu.update(dt)
        bridge.publish(world.current_time)
        rclpy.spin_once(sub, timeout_sec=0.0)

    # 基准：以真值起点为参照
    def baseline():
        t = truth()
        odom.reset(*t)
        imu.reset(t[2])
        return t

    base = baseline()

    # ---------------------------------------------------------------- 驱动
    if args.motion == "spin":
        bot.drive(0.0, 1.0)
    else:
        bot.drive(0.25, 0.0)

    print(f"[fuse] 驱动 {args.motion} {args.seconds}s，同步采集 ...", flush=True)
    samples = []
    t0 = time.time()
    last_report = t0
    while time.time() - t0 < args.seconds and app.is_running():
        world.step(render=True)
        odom.update(dt)
        imu.update(dt)
        bridge.publish(world.current_time)
        rclpy.spin_once(sub, timeout_sec=0.0)

        if latest["fused"] is not None:
            t = truth()
            f = latest["fused"]
            samples.append({
                "t": world.current_time,
                "truth_yaw_deg": math.degrees(t[2]),
                "wheel_yaw_deg": math.degrees(odom.yaw),
                "fused_yaw_deg": math.degrees(f[2]),
                "wheel_err_deg": math.degrees(abs(norm(odom.yaw - t[2]))),
                "fused_err_deg": math.degrees(abs(norm(f[2] - t[2]))),
            })
        now = time.time()
        if now - last_report > 5.0:
            if samples:
                s = samples[-1]
                print(f"[fuse]   t={s['t']:6.2f}s  "
                      f"真值={s['truth_yaw_deg']:+8.2f}°  "
                      f"轮式={s['wheel_yaw_deg']:+8.2f}°(误差{s['wheel_err_deg']:5.2f}°)  "
                      f"融合={s['fused_yaw_deg']:+8.2f}°(误差{s['fused_err_deg']:5.2f}°)",
                      flush=True)
            last_report = now

    bot.stop()

    # ---------------------------------------------------------------- 汇总
    print("\n" + "=" * 66, flush=True)
    result = {"motion": args.motion, "seconds": args.seconds,
              "samples": len(samples)}
    if not samples:
        print("[fuse] ❌ 未收到 /odometry/filtered —— EKF 可能没起来", flush=True)
        result["error"] = "no fused odometry"
    else:
        we = np.array([s["wheel_err_deg"] for s in samples])
        fe = np.array([s["fused_err_deg"] for s in samples])
        print(f"样本 {len(samples)} 条", flush=True)
        print(f"轮式里程计偏航误差: 均值 {we.mean():6.3f}°  最大 {we.max():6.3f}°",
              flush=True)
        print(f"EKF 融合偏航误差  : 均值 {fe.mean():6.3f}°  最大 {fe.max():6.3f}°",
              flush=True)
        if fe.mean() < we.mean():
            print(f"✅ 融合更好：均值误差降低 {100*(1-fe.mean()/we.mean()):.1f}%",
                  flush=True)
        else:
            print(f"❌ 融合更差：均值误差反而升高 "
                  f"{100*(fe.mean()/we.mean()-1):.1f}%", flush=True)
        result.update({"wheel_err_mean_deg": float(we.mean()),
                       "wheel_err_max_deg": float(we.max()),
                       "fused_err_mean_deg": float(fe.mean()),
                       "fused_err_max_deg": float(fe.max()),
                       "fusion_better": bool(fe.mean() < we.mean())})
        # 转动增量对比：解绕后比较，消除绕回与坐标系原点差异的影响。
        # 比对增量而非绝对角，是因为 EKF 的 odom 原点与本进程坐标系不同，
        # 绝对角含一个常量偏置，只有增量才反映各自的角度估计质量。
        if len(samples) > 2:
            t_un = unwrap([s["truth_yaw_deg"] for s in samples])
            w_un = unwrap([s["wheel_yaw_deg"] for s in samples])
            f_un = unwrap([s["fused_yaw_deg"] for s in samples])
            dt_y = math.radians(t_un[-1] - t_un[0])
            dw_y = math.radians(w_un[-1] - w_un[0])
            df_y = math.radians(f_un[-1] - f_un[0])
            print(f"真值转过 {math.degrees(dt_y):+9.3f}°"
                  f"（解绕后 {t_un[0]:+.1f}° → {t_un[-1]:+.1f}°）", flush=True)
            if abs(dt_y) > math.radians(5.0):
                sw = dw_y / dt_y
                sf = df_y / dt_y
                print(f"轮式推算 {math.degrees(dw_y):+9.3f}°  尺度因子 {sw:.4f}"
                      f"  → 角度误差 {abs(sw-1)*100:.2f}%", flush=True)
                print(f"融合推算 {math.degrees(df_y):+9.3f}°  尺度因子 {sf:.4f}"
                      f"  → 角度误差 {abs(sf-1)*100:.2f}%", flush=True)
                if abs(sf - 1) < abs(sw - 1):
                    print(f"✅ 融合的角位移尺度更准：{abs(sf-1)*100:.2f}% "
                          f"< {abs(sw-1)*100:.2f}%", flush=True)
                result["yaw_scale_wheel"] = float(sw)
                result["yaw_scale_fused"] = float(sf)
            else:
                print("（转动量太小，跳过尺度对比）", flush=True)
    print("=" * 66, flush=True)

    with open(os.path.join(out_dir, f"fusion_{args.motion}.json"), "w",
              encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    # 收尾
    ekf_proc.send_signal(signal.SIGINT)
    try:
        ekf_proc.wait(timeout=8)
    except subprocess.TimeoutExpired:
        os.killpg(os.getpgid(ekf_proc.pid), signal.SIGKILL)
    ekf_f.close()
    bridge.shutdown()
    app.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
