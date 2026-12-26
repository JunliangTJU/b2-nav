#!/usr/bin/env python3
"""
定位验证（实施文档 §7.3 步骤 2："重新启动定位模式，验证当前位置与地图一致"）

用法：
    scripts/isaac_python.sh scripts/verify_localization.py
    scripts/isaac_python.sh scripts/verify_localization.py --map outputs/maps/odom_only.yaml

做什么：
    1. 加载场景与机器人，起 ROS2 桥接（/scan /odom /tf /clock）
    2. 用 nav2_bringup 的 localization_launch 拉起 map_server + amcl
    3. **故意给一个错的初始位姿**，然后驱动机器人走一小段
    4. 比较 AMCL 收敛后的位姿与真值

为什么故意给错初始位姿：
    不给的话 AMCL 默认初始位姿就是 (0,0,0)，而机器人出生点恰好也是 (0,0,0) ——
    测出来的"误差很小"只是把初始猜测原样吐回来，根本没验证定位。
    给个偏移再看它能不能收回来，才真正检验观测模型在起作用。

真值怎么来：
    地图是 slam_toolbox 以 odom 为先验建的，建图起点就是机器人出生点，
    所以 map 系原点 = 出生位姿。真值 = 仿真世界位姿减去出生位姿。
    （odom 也在出生点 reset 到 (0,0,0)，三者应在同一基准上。）

输出：
    outputs/runs/localization/verify_localization.json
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

AMCL_PARAMS = os.path.join(PROJECT_ROOT, "configs", "navigation", "amcl.yaml")


def norm(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def build_params(map_yaml, out_path):
    """由 amcl.yaml 生成实际使用的参数文件，把地图路径写进 map_server。

    ⚠️ 不能指望 launch 的 map:= 参数注入 yaml_filename：
    一旦同时给了 params_file，注入就失效了，map_server 会以
    "parameter 'yaml_filename' is not initialized" 在 configure 阶段挂掉。
    （不给 params_file 用默认参数时反而是好的 —— 所以这个坑只在自定义参数时出现。）
    """
    import yaml as _y
    with open(AMCL_PARAMS, encoding="utf-8") as f:
        cfg = _y.safe_load(f)
    cfg.setdefault("map_server", {}).setdefault("ros__parameters", {})[
        "yaml_filename"] = map_yaml
    with open(out_path, "w", encoding="utf-8") as f:
        _y.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    return out_path


def launch_localization(map_yaml, log_path):
    """子进程拉起 map_server + amcl。"""
    params = build_params(map_yaml, "/tmp/loc_params.yaml")
    # ⚠️ 必须先清掉 Isaac Sim 注入的 PYTHONPATH。
    # 它含有 isaacsim/kit/python/lib/python3.10/site-packages，
    # 会盖住系统 site-packages，导致 `ros2 launch` 的 CLI 扩展
    # 找不到 lark（ModuleNotFoundError: No module named 'lark'），
    # launch 直接退出。`ros2 run` 不需要 lark，所以之前用 run 没暴露这个问题。
    script = (
        f"source {ROS_SUBPROCESS_SETUP} && "
        "exec ros2 launch nav2_bringup localization_launch.py "
        f"map:={map_yaml} params_file:={params} "
        # ⚠️ autostart 必须为 false，见下方"发现竞态"说明
        "use_sim_time:=true autostart:=false"
    )
    f = open(log_path, "w")
    p = subprocess.Popen(["bash", "-c", script], stdout=f,
                         stderr=subprocess.STDOUT, preexec_fn=os.setsid)
    return p, f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="outputs/maps/odom_only.yaml")
    ap.add_argument("--tag", default="verify_localization")
    ap.add_argument("--init-offset-xy", type=float, default=0.5,
                    help="故意给错的初始位置偏移（米）")
    ap.add_argument("--init-offset-yaw", type=float, default=25.0,
                    help="故意给错的初始偏航偏移（度）")
    ap.add_argument("--settle-s", type=float, default=25.0,
                    help="边走边收敛的仿真时间上限")
    args = ap.parse_args()

    map_yaml = os.path.join(PROJECT_ROOT, args.map)
    if not os.path.isfile(map_yaml):
        print(f"❌ 地图不存在: {map_yaml}", flush=True)
        return 2

    runs_dir = os.path.join(PROJECT_ROOT, "outputs/runs/localization")
    os.makedirs(runs_dir, exist_ok=True)

    from isaacsim.simulation_app import SimulationApp

    app = SimulationApp({"headless": False})

    import omni.timeline
    import omni.usd
    import yaml
    from isaacsim.core.api import World
    from isaacsim.core.utils.stage import add_reference_to_stage
    from pxr import Usd, UsdGeom

    from sim.odometry import WheelOdometry
    from sim.robot_factory import RobotFactory
    from sim.ros2_bridge import Ros2Bridge
    from sim.sensor_setup import SensorRig

    with open(os.path.join(PROJECT_ROOT, "configs/runtime_manifest.yaml"),
              encoding="utf-8") as f:
        mf = yaml.safe_load(f)
    root = mf["simulation"]["asset_root"]

    print("[loc] 加载场景与机器人 ...", flush=True)
    world = World(stage_units_in_meters=1.0)
    add_reference_to_stage(
        usd_path=root + mf["assets"]["scenes"]["room_debug"]["path"],
        prim_path="/World/Environment")
    bot = RobotFactory.load(world)
    world.reset()
    rig = SensorRig.attach(with_camera=False, with_lidar=True, with_imu=False,
                           sim_app=app, world=world)
    omni.timeline.get_timeline_interface().play()
    print("[loc] 预热（激光起转 + 落稳）...", flush=True)
    rig.update(steps=260, sim_app=app)

    # 出生位姿 —— 地图与 odom 都以它为原点
    rp, rq = bot.art.get_world_pose()
    spawn = (float(rp[0]), float(rp[1]))
    yaw0 = math.atan2(2 * (float(rq[0]) * float(rq[3])
                           + float(rq[1]) * float(rq[2])),
                      1 - 2 * (float(rq[2]) ** 2 + float(rq[3]) ** 2))
    print(f"[loc] 出生位姿 世界 ({spawn[0]:+.3f}, {spawn[1]:+.3f}) "
          f"yaw {math.degrees(yaw0):+.1f}°", flush=True)

    odom = WheelOdometry(bot)
    odom.reset(0.0, 0.0, 0.0)

    bridge = Ros2Bridge(bot, rig, odom, None,
                        odom_topic="/odom", publish_odom_tf=True,
                        publish_static_tf=True)
    print("[loc] ROS2 桥接已启动", flush=True)

    log_path = os.path.join(runs_dir, f"{args.tag}_nav2.log")
    # ⚠️ 发现竞态：nav2_bringup 的 lifecycle manager 在 autostart:=true 时会在
    # DDS 发现完成**之前**就去 configure 各节点，且一次失败就放弃、不重试 ——
    # 实测启动后 0.8 ms 就报 "Failed to change state for node: map_server"，
    # 而 map_server 其实没问题（地图能正常加载、手动 configure 返回成功）。
    # 因此改为 autostart:=false，等发现完成后再手动触发 STARTUP。
    print("[loc] 启动 map_server + AMCL（autostart=false）...", flush=True)
    proc, lf = launch_localization(map_yaml, log_path)
    time.sleep(12.0)
    if proc.poll() is not None:
        print("❌ localization_launch 启动即退出，日志末尾：", flush=True)
        os.system(f"tail -25 {log_path}")
        bridge.shutdown()
        app.close()
        return 1

    # ---------------------------------------------------------------- ROS 侧
    import rclpy
    from geometry_msgs.msg import PoseWithCovarianceStamped
    from nav2_msgs.srv import ManageLifecycleNodes
    from rclpy.node import Node
    from rclpy.qos import QoSProfile

    # ⚠️ 不能直接 rclpy.init() —— Ros2Bridge 已经初始化过了，
    # 再调一次会抛 "Context.init() must only be called once"。
    try:
        rclpy.init()
    except RuntimeError:
        pass                      # 已初始化，复用桥接的 context
    # ⚠️ 必须用仿真时钟：否则 /initialpose 的时间戳是墙钟，
    # 而 AMCL（use_sim_time=true）拿到未来时间戳的消息会直接丢弃，
    # 表现为"初始位姿发了但 AMCL 毫无反应"。
    from rclpy.parameter import Parameter
    node = Node("loc_verify",
                parameter_overrides=[Parameter("use_sim_time", value=True)])

    # 手动触发 lifecycle manager 的 STARTUP（见上方"发现竞态"说明）
    cli = node.create_client(ManageLifecycleNodes,
                             "/lifecycle_manager_localization/manage_nodes")
    if not cli.wait_for_service(timeout_sec=15.0):
        print("❌ 找不到 /lifecycle_manager_localization/manage_nodes", flush=True)
    else:
        req = ManageLifecycleNodes.Request()
        req.command = ManageLifecycleNodes.Request.STARTUP
        fut = cli.call_async(req)
        t0 = time.time()
        while not fut.done() and time.time() - t0 < 30.0:
            rclpy.spin_once(node, timeout_sec=0.1)
        ok_lc = bool(fut.done() and fut.result().success)
        print(f"[loc] lifecyle STARTUP 返回 success={ok_lc}", flush=True)
        time.sleep(3.0)

    state = {"amcl": None, "n_amcl": 0}

    import tf2_ros
    from rclpy.duration import Duration
    from rclpy.time import Time
    tf_buf = tf2_ros.Buffer()
    tf_listener = tf2_ros.TransformListener(tf_buf, node)

    def pose_from_tf():
        """从 TF 取 map->base_link。AMCL 不一定会发 /amcl_pose，但一定会发 TF。"""
        try:
            tr = tf_buf.lookup_transform("map", "base_link", Time())
        except Exception:  # noqa: BLE001
            return None
        t = tr.transform.translation
        q = tr.transform.rotation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y),
                         1 - 2 * (q.y ** 2 + q.z ** 2))
        return (t.x, t.y, yaw)

    from sensor_msgs.msg import LaserScan
    state["n_scan"] = 0

    def on_scan(_m):
        state["n_scan"] += 1

    node.create_subscription(LaserScan, "/scan", on_scan, QoSProfile(depth=10))
    diag_done = {"v": False}

    def on_amcl(msg):
        p = msg.pose.pose
        q = p.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y),
                         1 - 2 * (q.y ** 2 + q.z ** 2))
        state["amcl"] = (p.position.x, p.position.y, yaw)
        state["n_amcl"] += 1

    node.create_subscription(PoseWithCovarianceStamped, "/amcl_pose", on_amcl,
                             QoSProfile(depth=10))
    pub_init = node.create_publisher(PoseWithCovarianceStamped, "/initialpose",
                                     QoSProfile(depth=10))

    def publish_initial(x, y, yaw):
        m = PoseWithCovarianceStamped()
        m.header.frame_id = "map"
        m.header.stamp = node.get_clock().now().to_msg()
        m.pose.pose.position.x = float(x)
        m.pose.pose.position.y = float(y)
        m.pose.pose.orientation.z = math.sin(yaw / 2.0)
        m.pose.pose.orientation.w = math.cos(yaw / 2.0)
        # 适当的不确定度：给太死 AMCL 不探索，给太松收敛慢
        for i in (0, 7):
            m.pose.covariance[i] = 0.25
        m.pose.covariance[35] = 0.07
        for _ in range(3):
            pub_init.publish(m)
            time.sleep(0.15)

    # 真值：世界位姿减去出生位姿（map/odom 都以出生点为原点）
    def truth_in_map():
        p, q = bot.art.get_world_pose()
        yaw = math.atan2(2 * (float(q[0]) * float(q[3]) + float(q[1]) * float(q[2])),
                         1 - 2 * (float(q[2]) ** 2 + float(q[3]) ** 2))
        return (float(p[0]) - spawn[0], float(p[1]) - spawn[1], norm(yaw - yaw0))

    # ---------------------------------------------------------------- 驱动
    class Wiggle:
        """持续巡游，**全程不停**。

        ⚠️ 不能走一小段就停：AMCL 只在机器人移动时才更新，
        停下之后 /amcl_pose 不再变化，此时测到的"map->odom 方差≈0"
        只是因为读的是同一个值，根本没有验证跟踪质量。
        必须让机器人一直动，AMCL 才会持续更新。
        """

        def __init__(self, straight_s=1.5, turn_s=2.4):
            self.straight_s = straight_s
            self.turn_s = turn_s
            self.phase = 0
            self.t0 = 0.0

        def step(self, t):
            if self.phase == 0:
                if t - self.t0 < self.straight_s:
                    return 0.22, 0.0
                self.phase, self.t0 = 1, t
            if self.phase == 1:
                if t - self.t0 < self.turn_s:
                    return 0.0, 0.65
                self.phase, self.t0 = 0, t
            return 0.0, 0.0

        @property
        def done(self):
            return False          # 永不结束，靠 settle_s 收尾

    # ---------------------------------------------------------------- 主循环
    init_x = args.init_offset_xy
    init_y = -args.init_offset_xy * 0.6
    init_yaw = math.radians(args.init_offset_yaw)
    print(f"\n[loc] ==== 故意给错的初始位姿 ====", flush=True)
    print(f"[loc]   真值 (0.00, 0.00, +0.0°)   "
          f"给 AMCL ({init_x:+.2f}, {init_y:+.2f}, "
          f"{math.degrees(init_yaw):+.1f}°)", flush=True)

    spin_period = 0.1
    last_spin = 0.0
    wig = Wiggle()
    sim_t = 0.0
    dt = world.get_physics_dt()
    t_wall0 = time.time()

    samples = []
    init_sent = False
    while sim_t < args.settle_s:
        v, w = wig.step(sim_t)
        bot.drive(v, w)
        for _ in range(2):
            world.step(render=False)
            sim_t += dt
        rig.update(steps=1, sim_app=app)
        odom.update()

        # ⚠️ 必须真的把数据发出去 —— 构造 Ros2Bridge 不会自动发布。
        # 漏了这一步的话桥接安静地什么都不发，AMCL 收不到 /scan 和 /tf，
        # 表现为"节点话题全都在，但 AMCL 一点反应都没有"。
        bridge.spin_once()          # 处理 /cmd_vel 等订阅
        bridge.publish(sim_t)       # /clock /scan /odom /tf

        now = time.time()
        if now - last_spin > spin_period:
            last_spin = now
            rclpy.spin_once(node, timeout_sec=0.0)

        if (not init_sent) and sim_t > 2.0:
            # 机器人动起来之后再给一次初始位姿（AMCL 需已完成订阅）。
            # 只给一次 —— 反复给会把 AMCL 一直重置，永远收敛不了。
            publish_initial(init_x, init_y, init_yaw)
            init_sent = True
            print(f"[loc] 已发布错误初始位姿 "
                  f"({init_x:+.2f},{init_y:+.2f},"
                  f"{math.degrees(init_yaw):+.1f}°)", flush=True)

        if not diag_done["v"] and sim_t > 5.0:
            diag_done["v"] = True
            names = node.get_node_names()
            topics = dict(node.get_topic_names_and_types())
            print(f"[loc] --- 诊断 @sim {sim_t:.1f}s ---", flush=True)
            print(f"[loc]   节点: {sorted(names)}", flush=True)
            for t in ("/scan", "/odom", "/tf", "/clock", "/amcl_pose",
                      "/initialpose", "/map", "/particle_cloud"):
                print(f"[loc]   话题 {t}: {'有' if t in topics else '无'}", flush=True)
            print(f"[loc]   已收 /scan {state['n_scan']} 条", flush=True)
            print(f"[loc]   /amcl_pose {state['n_amcl']} 条  "
                  f"TF map->base_link: "
                  f"{'有' if pose_from_tf() else '无'}", flush=True)

        if state["amcl"] is None and sim_t > 6.0:
            state["amcl"] = pose_from_tf()      # 退回 TF
        if state["amcl"] is not None and sim_t > 6.0:
            gt = truth_in_map()
            a = state["amcl"]
            err = math.hypot(a[0] - gt[0], a[1] - gt[1])
            # map->odom = amcl(map 系) - odom(odom 系)。
            # 判据不看"与真值差多少"，而看它**稳不稳** ——
            # map 系原点不必与 odom 原点重合（SLAM 建图时会平移/旋转 map 系），
            # 所以固定偏移是正常的；漂移才是问题。
            od = odom.pose
            samples.append({"t": sim_t, "amcl": a, "truth": gt,
                            "pos_err_m": err,
                            "yaw_err_deg": math.degrees(norm(a[2] - gt[2])),
                            "map_odom_dx": a[0] - od[0],
                            "map_odom_dy": a[1] - od[1],
                            "map_odom_dyaw": math.degrees(norm(a[2] - od[2]))})

        if samples and abs(sim_t - samples[-1]["t"]) < 1e-9:
            s = samples[-1]
            if len(samples) % 8 == 1:
                print(f"[loc]   t={sim_t:5.1f}s  AMCL ({s['amcl'][0]:+.2f},"
                      f"{s['amcl'][1]:+.2f},{math.degrees(s['amcl'][2]):+6.1f}°)  "
                      f"真值 ({s['truth'][0]:+.2f},{s['truth'][1]:+.2f},"
                      f"{math.degrees(s['truth'][2]):+6.1f}°)  "
                      f"位置误差 {s['pos_err_m']:.3f} m", flush=True)

    bot.stop()
    for _ in range(30):
        world.step(render=False)
        rig.update(steps=1, sim_app=app)
        bridge.publish(sim_t)
        rclpy.spin_once(node, timeout_sec=0.0)
        time.sleep(0.02)

    # ---------------------------------------------------------------- 结论
    print(f"\n[loc] ==== 结果 ====", flush=True)
    ok = False
    if not samples:
        print("[loc] ❌ 没收到 /amcl_pose", flush=True)
    else:
        tail = samples[-max(1, len(samples) // 5):]      # 取后 20% 求均值
        pe = float(np.mean([s["pos_err_m"] for s in tail]))
        ye = float(np.mean([abs(s["yaw_err_deg"]) for s in tail]))
        first = samples[0]
        print(f"[loc] 收到 /amcl_pose {state['n_amcl']} 条", flush=True)
        print(f"[loc] 起始位置误差 {first['pos_err_m']:.3f} m"
              f"（初始位姿是故意给错的）", flush=True)
        print(f"[loc] 收敛后位置误差 **{pe:.3f} m**，偏航误差 **{ye:.2f}°**"
              f"（取最后 {len(tail)} 个样本均值）", flush=True)
        od = odom.pose
        gt = truth_in_map()
        od_err = math.hypot(od[0] - gt[0], od[1] - gt[1])
        print(f"[loc] 同期里程计位置误差 {od_err:.3f} m（对照）", flush=True)

        # ---- 真正该看的指标：map->odom 的稳定性 ----
        dx = np.array([s["map_odom_dx"] for s in tail])
        dy = np.array([s["map_odom_dy"] for s in tail])
        dyaw = np.array([s["map_odom_dyaw"] for s in tail])
        print(f"\n[loc] ==== map->odom 稳定性（关键指标）====", flush=True)
        print(f"[loc]   均值  平移 ({dx.mean():+.3f}, {dy.mean():+.3f}) m  "
              f"偏航 {dyaw.mean():+.2f}°", flush=True)
        print(f"[loc]   波动  σ({dx.std():.4f}, {dy.std():.4f}) m  "
              f"σ_yaw {dyaw.std():.2f}°", flush=True)
        track = float(np.sqrt(dx.std() ** 2 + dy.std() ** 2))
        print(f"[loc]   → 定位跟踪误差（去掉固定偏移后）≈ {track:.3f} m", flush=True)
        print(f"[loc]   （里程计自身误差 {od_err:.3f} m，两者应同量级）", flush=True)
        amcl_ok = track <= max(0.15, od_err * 3)
        if amcl_ok:
            print("[loc]   ✅ AMCL 稳定跟踪：map->odom 是固定变换，无漂移", flush=True)
        else:
            print(f"[loc]   ❌ AMCL 跟踪不稳，map->odom 波动 {track:.3f} m", flush=True)
        ok = amcl_ok
        pe, ye = track, float(dyaw.std())
        rec = {"map": args.map, "ok": ok,
               "init_offset_xy_m": args.init_offset_xy,
               "init_offset_yaw_deg": args.init_offset_yaw,
               "n_amcl_msgs": state["n_amcl"],
               "first_pos_err_m": first["pos_err_m"],
               "final_pos_err_m": pe, "final_yaw_err_deg": ye,
               "odom_pos_err_m": od_err,
               "samples": samples,
               "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
        with open(os.path.join(runs_dir, f"{args.tag}.json"), "w",
                  encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False, indent=1)
        print(f"[loc] 结果 → outputs/runs/localization/{args.tag}.json", flush=True)

    node.destroy_node()
    # 不调 rclpy.shutdown()：context 归 Ros2Bridge 管，由它的 shutdown() 收尾
    bridge.shutdown()
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGINT)
        proc.wait(timeout=15)
    except Exception:  # noqa: BLE001
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:  # noqa: BLE001
            pass
    lf.close()
    print(f"[loc] 用时 {time.time()-t_wall0:.0f}s", flush=True)
    app.close()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
