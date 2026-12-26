#!/usr/bin/env python3
"""
在 ROS2 中运行仿真机器人（实施文档 §7.1 / §7.2）

启动仿真并把 JetBot 接到 ROS2，供 SLAM Toolbox / Nav2 使用。

用法：
    scripts/isaac_python.sh scripts/run_sim_ros2.py                # 带窗口，一直跑
    scripts/isaac_python.sh scripts/run_sim_ros2.py --duration 60  # 跑 60 秒后退出
    scripts/isaac_python.sh scripts/run_sim_ros2.py --no-lidar     # 不接激光（省资源）

发布的接口见 sim/ros2_bridge.py 的说明。另开终端可用：
    ros2 topic list
    ros2 topic hz /scan
    ros2 topic echo /odom --once
    ros2 run teleop_twist_keyboard teleop_twist_keyboard    # 遥控

⚠️ 必须带窗口运行：headless 下相机不出图，而能让相机出图的
   rep.orchestrator.step() 会永久破坏 RTX 激光管线。
"""

import argparse
import os
import shlex
import sys
import time

PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
sys.path.insert(0, PROJECT_ROOT)
ROS_SUBPROCESS_SETUP = shlex.quote(os.path.join(PROJECT_ROOT, "scripts", "ros_subprocess.bash"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=0.0,
                    help="运行时长（秒），0 表示一直运行")
    ap.add_argument("--scene", default="room_debug")
    ap.add_argument("--no-lidar", action="store_true")
    ap.add_argument("--no-camera", action="store_true")
    ap.add_argument("--headless", action="store_true",
                    help="不推荐：headless 下相机无输出")
    ap.add_argument("--fused", action="store_true",
                    help="启用 robot_localization EKF：桥只发 /wheel/odom，"
                         "/odom 与 odom->base_link 由 EKF 发布")
    args = ap.parse_args()

    import yaml

    with open(os.path.join(PROJECT_ROOT, "configs", "runtime_manifest.yaml"),
              encoding="utf-8") as f:
        manifest = yaml.safe_load(f)
    asset_root = manifest["simulation"]["asset_root"]
    scene_usd = asset_root + manifest["assets"]["scenes"][args.scene]["path"]

    print("[ros2] 启动 Isaac Sim ...", flush=True)
    from isaacsim.simulation_app import SimulationApp

    app = SimulationApp({"headless": args.headless})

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
    bot = RobotFactory.load(world)
    world.reset()

    print("[ros2] 装配传感器 ...", flush=True)
    rig = SensorRig.attach(with_camera=not args.no_camera,
                           with_lidar=not args.no_lidar,
                           with_imu=True, sim_app=app, world=world)

    omni.timeline.get_timeline_interface().play()
    dt = world.get_physics_dt()

    odom = WheelOdometry(bot)
    imu = ImuIntegrator(rig.imu) if rig.imu is not None else None
    _tp, _tq = bot.art.get_world_pose()
    import math
    _yaw = math.atan2(2 * (_tq[0] * _tq[3] + _tq[1] * _tq[2]),
                      1 - 2 * (_tq[2] ** 2 + _tq[3] ** 2))
    odom.reset(float(_tp[0]), float(_tp[1]), _yaw)
    if imu is not None:
        imu.reset(_yaw)

    print("[ros2] 建立 ROS2 接口 ...", flush=True)
    bridge = Ros2Bridge(
        bot, rig, odom, imu,
        odom_topic="/wheel/odom" if args.fused else "/odom",
        publish_odom_tf=not args.fused,
    )

    ekf_proc = ekf_f = None
    if args.fused:
        import subprocess as _sp
        cfg = os.path.join(PROJECT_ROOT, "configs", "navigation", "ekf.yaml")
        logp = "/tmp/ekf_diag.log"
        ekf_f = open(logp, "w")
        ekf_proc = _sp.Popen(
            ["bash", "-c",
             f"source {ROS_SUBPROCESS_SETUP} && "
             f"exec ros2 run robot_localization ekf_node --ros-args --params-file {cfg}"],
            stdout=ekf_f, stderr=_sp.STDOUT, preexec_fn=os.setsid)
        print(f"[ros2] EKF 已启动 pid={ekf_proc.pid} 日志={logp}", flush=True)

    print("\n" + "=" * 62)
    print("ROS2 接口已就绪。另开终端可执行：")
    print("    ros2 topic list")
    print("    ros2 topic hz /scan          # 应有约 10 Hz（累积满一周才发）")
    print("    ros2 topic echo /odom --once")
    print("    ros2 topic echo /imu/data --once")
    print("    ros2 run teleop_twist_keyboard teleop_twist_keyboard")
    print("=" * 62 + "\n", flush=True)

    t0 = time.time()
    last_report = t0
    try:
        while app.is_running():
            world.step(render=True)
            sim_t = world.current_time
            odom.update(dt)
            if imu is not None:
                imu.update(dt)
            bridge.publish(sim_t)

            now = time.time()
            if now - last_report >= 10.0:
                c = bridge.counters
                print(f"[ros2] sim_t={sim_t:7.2f}s  "
                      f"发布 clock={c['clock']} odom={c['odom']} "
                      f"scan={c['scan']} imu={c['imu']}  "
                      f"收到 cmd_vel={c['cmd']}  "
                      f"位置=({odom.x:+.2f},{odom.y:+.2f})", flush=True)
                last_report = now

            if args.duration > 0 and (now - t0) >= args.duration:
                print(f"[ros2] 达到指定时长 {args.duration}s，退出", flush=True)
                break
    except KeyboardInterrupt:
        print("[ros2] 收到中断", flush=True)
    finally:
        if ekf_proc is not None:
            import signal as _sig
            ekf_proc.send_signal(_sig.SIGINT)
            try:
                ekf_proc.wait(timeout=8)
            except Exception:
                os.killpg(os.getpgid(ekf_proc.pid), _sig.SIGKILL)
            ekf_f.close()
        bridge.shutdown()
        print(f"[ros2] 统计: {bridge.counters}", flush=True)
        app.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
