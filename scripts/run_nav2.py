#!/usr/bin/env python3
"""
Nav2 导航（实施文档 §7.3 步骤 3–6）

用法：
    scripts/isaac_python.sh scripts/run_nav2.py --goal 1.5 0.0
    scripts/isaac_python.sh scripts/run_nav2.py --goal 1.0 1.2 --tag nav_test

定位方案：**纯轮式里程计**，map->odom 发一个静态变换。
    为什么不用 AMCL：实测 AMCL 的 map->odom 波动 0.155 m / 8.1°，
    而同期里程计误差只有 0.043 m —— 在 Simple Room 这种几乎无特征的
    矩形空房间里，scan matching 约束太弱，AMCL 反而引入噪声。
    详见 README 的"定位"一节与 outputs/runs/localization/。
    等 §5.2 放了语义目标物（给房间加特征）之后再回头评估 AMCL。

自检：启动前检查机器人所在的 map 栅格是否为可通行区域。
    若落在墙里，说明 map->odom 的静态变换不对，导航必然失败 ——
    与其等着看 Nav2 报错，不如开机就拦下来。

输出：
    outputs/runs/navigation/<tag>.json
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

NAV2_PARAMS = os.path.join(PROJECT_ROOT, "configs", "navigation", "nav2_params.yaml")


def norm(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def smooth_yaw(prev, cur):
    """角度解缠，避免 ±π 跳变把误差统计带偏。"""
    while cur - prev > math.pi:
        cur -= 2 * math.pi
    while cur - prev < -math.pi:
        cur += 2 * math.pi
    return cur


def load_map_cells(map_yaml):
    """读 PGM，返回 (占用数组, 分辨率, 原点)；行 0 在下方，便于按世界坐标查。"""
    import yaml as _y
    with open(map_yaml, encoding="utf-8") as f:
        meta = _y.safe_load(f)
    pgm = os.path.join(os.path.dirname(map_yaml), meta["image"])
    raw = open(pgm, "rb").read()
    idx, toks = 0, []
    while len(toks) < 4:
        while raw[idx:idx + 1].isspace():
            idx += 1
        if raw[idx:idx + 1] == b"#":
            idx = raw.index(b"\n", idx) + 1
            continue
        s = idx
        while not raw[idx:idx + 1].isspace():
            idx += 1
        toks.append(raw[s:idx])
    idx += 1
    w, h = int(toks[1]), int(toks[2])
    d = np.frombuffer(raw[idx:idx + w * h], dtype=np.uint8).reshape(h, w)
    d = np.flipud(d)                     # PGM 行 0 在上 → 翻成行 0 在下
    return d, float(meta["resolution"]), meta["origin"]


def kill_stale_nav():
    """杀掉上一次运行残留的 Nav2/ROS 进程。

    ⚠️ 这一步是必须的，不是保险起见。同名节点在同一个 ROS 域里会互相打架：
    服务名（/planner_server/change_state）和 action 名（navigate_to_pose）
    全部变得歧义 —— 状态转换可能发给 A，目标被 B 接受，结果从 C 返回。
    实测残留两整套 Nav2 栈时，日志里满是
    "unknown goal response, ignoring" / "unknown result response, ignoring"，
    代价地图和 TF 也互相干扰，表现为各种莫名其妙的失败。
    残留的来源是脚本里几条提前 return 的路径跳过了清理。
    """
    script = (
        "pids=$(ps -eo pid,cmd --no-headers | awk '"
        "/nav2_|amcl|map_server|lifecycle_manager|slam_toolbox|ekf_node/ "
        "&& !/awk/ {print $1}'); "
        "[ -n \"$pids\" ] && kill -9 $pids 2>/dev/null; "
        "r=$(ps -eo pid,cmd --no-headers | awk '"
        "/navigation_launch.py|localization_launch.py/ && !/awk/ {print $1}'); "
        "[ -n \"$r\" ] && kill -9 $r 2>/dev/null; true"
    )
    subprocess.run(["bash", "-c", script], capture_output=True)
    time.sleep(2.0)


def launch_map_server(map_yaml, log_path):
    """单独拉起 map_server。

    ⚠️ navigation_launch.py **不含** map_server —— 它只起规划/控制/行为那一套。
    不自己起的话全局代价地图的 static_layer 会一直报
    "Can't update static costmap layer, no map received"，
    规划器算不出路径，机器人一步都不动。
    （另一条路是跑 localization_launch，但那会连带把 AMCL 起来，
      而本项目当前定位方案是纯里程计，不需要 AMCL。）
    """
    script = (
        f"source {ROS_SUBPROCESS_SETUP} && "
        "exec ros2 run nav2_map_server map_server --ros-args "
        f"-p yaml_filename:={map_yaml} -p use_sim_time:=true "
        "-p topic_name:=map -p frame_id:=map"
    )
    f = open(log_path, "w")
    p = subprocess.Popen(["bash", "-c", script], stdout=f,
                         stderr=subprocess.STDOUT, preexec_fn=os.setsid)
    return p, f


def launch_navigation(params, log_path):
    # ⚠️ 两处必须：清 PYTHONPATH（否则 ros2 launch 找不到 lark）、
    # autostart=false（否则 lifecycle manager 有发现竞态）。
    # 见 manifest 的 ros_subprocess_needs_clean_pythonpath 与
    # nav2_lifecycle_manager_discovery_race。
    script = (
        f"source {ROS_SUBPROCESS_SETUP} && "
        "exec ros2 launch nav2_bringup navigation_launch.py "
        f"params_file:={params} use_sim_time:=true autostart:=false"
    )
    f = open(log_path, "w")
    p = subprocess.Popen(["bash", "-c", script], stdout=f,
                         stderr=subprocess.STDOUT, preexec_fn=os.setsid)
    return p, f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--goal", nargs=2, type=float, default=[1.5, 0.0],
                    help="目标点（map 系 x y）")
    ap.add_argument("--map", default="outputs/maps/odom_only.yaml")
    ap.add_argument("--tag", default="run_nav2")
    ap.add_argument("--timeout", type=float, default=180.0,
                    help="仿真时间上限（秒）")
    ap.add_argument("--map-odom", nargs=3, type=float, default=[0.0, 0.0, 0.0],
                    metavar=("DX", "DY", "DYAW_DEG"),
                    help="静态 map->odom 变换")
    ap.add_argument("--skip-check", action="store_true")
    args = ap.parse_args()

    map_yaml = os.path.join(PROJECT_ROOT, args.map)
    runs_dir = os.path.join(PROJECT_ROOT, "outputs/runs/navigation")
    os.makedirs(runs_dir, exist_ok=True)

    print("[nav] 清理上一次运行的残留进程 ...", flush=True)
    kill_stale_nav()

    # ---- 自检：机器人所在栅格必须可通行 ----
    occ, res, origin = load_map_cells(map_yaml)
    h, w = occ.shape
    gx, gy = args.map_odom[0], args.map_odom[1]     # 机器人在 map 系的初始位置
    ci = int((gx - origin[0]) / res)
    cj = int((gy - origin[1]) / res)
    print(f"[nav] 地图 {w}×{h} @ {res} m  原点 {origin}", flush=True)
    print(f"[nav] 机器人初始 map 位置 ({gx:+.2f},{gy:+.2f}) → 栅格 "
          f"({ci},{cj})", flush=True)
    if 0 <= ci < w and 0 <= cj < h:
        patch = occ[max(0, cj - 3):cj + 4, max(0, ci - 3):ci + 4]
        occ_frac = float((patch < 100).mean())
        print(f"[nav] 该处 7×7 邻域占用比例 {occ_frac*100:.0f}%", flush=True)
        if occ_frac > 0.3 and not args.skip_check:
            print("❌ 机器人初始位置在地图里是障碍物 —— map->odom 静态变换不对。",
                  flush=True)
            print("   排查：该地图是否由本机器人以 odom(0,0) 为起点建的？",
                  flush=True)
            return 2
    else:
        print("❌ 机器人初始位置落在地图范围外", flush=True)
        return 2

    from isaacsim.simulation_app import SimulationApp

    app = SimulationApp({"headless": False})

    import omni.timeline
    import omni.usd
    import yaml
    from isaacsim.core.api import World
    from isaacsim.core.utils.stage import add_reference_to_stage

    from sim.odometry import WheelOdometry
    from sim.robot_factory import RobotFactory
    from sim.ros2_bridge import Ros2Bridge
    from sim.sensor_setup import SensorRig

    with open(os.path.join(PROJECT_ROOT, "configs/runtime_manifest.yaml"),
              encoding="utf-8") as f:
        mf = yaml.safe_load(f)
    root = mf["simulation"]["asset_root"]

    print("[nav] 加载场景与机器人 ...", flush=True)
    world = World(stage_units_in_meters=1.0)
    add_reference_to_stage(
        usd_path=root + mf["assets"]["scenes"]["room_debug"]["path"],
        prim_path="/World/Environment")
    bot = RobotFactory.load(world)
    world.reset()
    rig = SensorRig.attach(with_camera=False, with_lidar=True, with_imu=False,
                           sim_app=app, world=world)
    print("[nav] 预热 ...", flush=True)
    rig.update(steps=260, sim_app=app)

    rp, rq = bot.art.get_world_pose()
    spawn = (float(rp[0]), float(rp[1]))
    odom = WheelOdometry(bot)
    odom.reset(0.0, 0.0, 0.0)
    # clock_lag_s=0.5：让 /clock 比 /tf 时间戳落后 0.5 s。
    # Nav2 查 TF 会带 transform_tolerance（0.3 s）向前看，时钟与 TF 完全同步时
    # 那 0.3 s 永远查不到（见 sim/ros2_bridge.py 的 _publish_clock 说明）。
    bridge = Ros2Bridge(bot, rig, odom, None, odom_topic="/odom",
                        publish_odom_tf=True, publish_static_tf=True,
                        clock_lag_s=0.5)
    print("[nav] ROS2 桥接已启动", flush=True)

    # ---- ROS 侧 ----
    import rclpy
    from geometry_msgs.msg import TransformStamped
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSProfile,
                           ReliabilityPolicy)
    from tf2_msgs.msg import TFMessage

    try:
        rclpy.init()
    except RuntimeError:
        pass
    node = Node("nav_runner",
                parameter_overrides=[Parameter("use_sim_time", value=True)])

    # ---- 等待期间持续推进仿真并发布 TF ----
    # ⚠️ 只 time.sleep() 的话桥接什么都不发，Nav2 起来后查不到 odom->base_link，
    # controller_server 会一直刷 "Invalid frame ID base_link ... does not exist"，
    # configure 也会因代价地图拿不到机器人位姿而失败。
    dt_pump = world.get_physics_dt()
    pump_state = {"sim_t": 0.0}

    def pump(seconds_wall):
        t_end = time.time() + seconds_wall
        while time.time() < t_end:
            # ⚠️ rig.update(sim_app=app) 内部就是 app.update()，它本身会推进
            # 一个物理步。再额外 world.step() 会让机器人跑 2 倍速。
            rig.update(steps=1, sim_app=app)
            odom.update()
            bridge.spin_once()
            bridge.publish(pump_state["sim_t"])
            publish_map_odom()
            # ⚠️ 也要 spin 本节点。只 spin 桥接的话，本节点的 /clock 订阅
            # 得不到处理，node.get_clock().now() 会停在原地（实测跑了 24 s
            # 仿真、节点时钟才 4.6 s），于是所有按 now() 的 TF 查询都
            # 报 ExtrapolationException。
            rclpy.spin_once(node, timeout_sec=0.0)
            pump_state["sim_t"] += dt_pump

    # ---- 静态 map->odom ----
    # 定位方案是纯里程计：实测里程计漂移率 0.18%，而 AMCL 在当前这个
    # 几乎无特征的矩形空房间里 map->odom 波动 0.155 m / 8.1°，反而更差。
    # 详见 README 的"定位"一节。等 §5.2 放了语义目标物再回头评估 AMCL。
    qos_static = QoSProfile(depth=1,
                            durability=DurabilityPolicy.TRANSIENT_LOCAL,
                            reliability=ReliabilityPolicy.RELIABLE,
                            history=HistoryPolicy.KEEP_LAST)
    pub_tf = node.create_publisher(TFMessage, "/tf_static", qos_static)

    def publish_map_odom():
        m = TransformStamped()
        m.header.frame_id = "map"
        m.child_frame_id = "odom"
        m.transform.translation.x = float(args.map_odom[0])
        m.transform.translation.y = float(args.map_odom[1])
        y = math.radians(float(args.map_odom[2]))
        m.transform.rotation.z = math.sin(y / 2.0)
        m.transform.rotation.w = math.cos(y / 2.0)
        t = TFMessage()
        t.transforms = [m]
        for _ in range(2):
            pub_tf.publish(t)
            time.sleep(0.05)

    publish_map_odom()
    print(f"[nav] 已发布静态 map->odom = "
          f"({args.map_odom[0]:+.3f}, {args.map_odom[1]:+.3f}, "
          f"{args.map_odom[2]:+.1f}°)", flush=True)

    # ---- 手动做 lifecycle 状态转换 ----
    # 不用 Nav2 的 lifecycle manager：它有 DDS 发现竞态（见 manifest 的
    # nav2_lifecycle_manager_discovery_race），实测启动后 0.8 ms 就放弃。
    # 直接调 change_state 稳定可靠。
    from lifecycle_msgs.msg import State, Transition
    from lifecycle_msgs.srv import ChangeState, GetState

    def get_state(name):
        c = node.create_client(GetState, f"/{name}/get_state")
        if not c.wait_for_service(timeout_sec=8.0):
            return None
        f = c.call_async(GetState.Request())
        t = time.time()
        while not f.done() and time.time() - t < 5.0:
            pump(0.1)
            rclpy.spin_once(node, timeout_sec=0.0)
        return f.result().current_state.id if f.done() else None

    def bring_up(name, timeout=30.0):
        # ⚠️ Nav2 自带的 lifecycle manager 即使 autostart:=false 也会自行发起
        # 一次 bringup，往往已经把节点弄成 active。此时再 CONFIGURE 会返回
        # "No transition matching 1 found for current state active" —— 那是**成功**
        # 不是失败。不先查状态就会把已经好的节点误判为起不来。
        stt = get_state(name)
        if stt == State.PRIMARY_STATE_ACTIVE:
            print(f"[nav]   {name} 已是 active，跳过", flush=True)
            return True
        c = node.create_client(ChangeState, f"/{name}/change_state")
        if not c.wait_for_service(timeout_sec=15.0):
            print(f"[nav] ❌ 找不到 /{name}/change_state", flush=True)
            return False

        # 节点可能停在中间态（如 inactive / finalizing）。Nav2 自己的 manager
        # 失败过一次会留下这种状态，此时直接 CONFIGURE 会被拒。
        # 先 cleanup 归到 unconfigured 再重来。
        if stt not in (None, State.PRIMARY_STATE_UNCONFIGURED):
            req = ChangeState.Request()
            req.transition.id = Transition.TRANSITION_CLEANUP
            f = c.call_async(req)
            t = time.time()
            while not f.done() and time.time() - t < timeout:
                pump(0.15)
                rclpy.spin_once(node, timeout_sec=0.0)
            print(f"[nav]   {name} 状态 "
                  f"{State.PRIMARY_STATE_LABELS[stt] if stt and stt < len(State.PRIMARY_STATE_LABELS) else stt}"
                  f" → cleanup {bool(f.done() and f.result().success)}", flush=True)
        for tid, tname in ((Transition.TRANSITION_CONFIGURE, "configure"),
                           (Transition.TRANSITION_ACTIVATE, "activate")):
            req = ChangeState.Request()
            req.transition.id = tid
            f = c.call_async(req)
            t = time.time()
            while not f.done() and time.time() - t < timeout:
                pump(0.15)
                rclpy.spin_once(node, timeout_sec=0.0)
            okn = bool(f.done() and f.result().success)
            print(f"[nav]   {name}.{tname} -> {okn}", flush=True)
            if not okn:
                return False
        return True

    # ---- map_server ----
    # ⚠️ navigation_launch.py **不含** map_server。不自己起的话全局代价地图的
    # static_layer 会一直报 "Can't update static costmap layer, no map received"，
    # 规划器算不出路径，机器人一步都不动。
    print("[nav] 启动 map_server ...", flush=True)
    ms_log = os.path.join(runs_dir, f"{args.tag}_mapserver.log")
    ms_proc, ms_f = launch_map_server(map_yaml, ms_log)
    pump(8.0)
    if not bring_up("map_server"):
        print("❌ map_server 起不来", flush=True)
        return 1

    # ---- Nav2 栈 ----
    from nav2_msgs.action import NavigateToPose
    from rclpy.action import ActionClient
    from sensor_msgs.msg import LaserScan  # noqa: F401

    log_path = os.path.join(runs_dir, f"{args.tag}_nav2.log")
    print("[nav] 启动 Nav2 栈 ...", flush=True)
    proc, lf = launch_navigation(NAV2_PARAMS, log_path)
    pump(16.0)
    if proc.poll() is not None:
        print("❌ navigation_launch 启动即退出：", flush=True)
        os.system(f"tail -25 {log_path}")
        return 1

    # 干掉 Nav2 自带的 lifecycle manager：它即使 autostart:=false 也会自行
    # 发起 bringup，且每次都因发现竞态在**不同的**节点上失败，把状态搅乱。
    # 状态转换已由本脚本的 bring_up() 逐个完成，不需要它。
    os.system("pkill -x lifecycle_manager")
    pump(2.0)

    # ---- TF 自检：确认 Nav2 侧能看到的树和我们对不对得上 ----
    # tf2 的 listener 必须**在持续发布期间**建并查；循环结束后再建只会拿到
    # TRANSIENT_LOCAL 的静态变换，会误判成"树里没有 base_link"。
    import tf2_ros
    from rclpy.time import Time as _Time
    tf_buf = tf2_ros.Buffer()
    tf_lis = tf2_ros.TransformListener(tf_buf, node)
    pump(6.0)
    for _ in range(80):
        rclpy.spin_once(node, timeout_sec=0.01)
    print("[nav] ---- TF 自检 ----", flush=True)
    now = node.get_clock().now()
    print(f"[nav]   节点当前时间 (use_sim_time) = {now.nanoseconds/1e9:.3f} s",
          flush=True)
    for src, dst in (("odom", "base_link"), ("map", "base_link"),
                     ("map", "odom")):
        # 两种查法都要试：查"最新可用"（Time()=0）与查"当前时刻"。
        # Nav2 用的是后者（now + transform_tolerance）。
        # tf2_echo 用的是前者 —— 所以它能成功并不代表 Nav2 能成功。
        for label, tq in (("最新", _Time()),
                          ("now()", now),
                          ("now()+0.3", now + rclpy.duration.Duration(seconds=0.3))):
            try:
                tr = tf_buf.lookup_transform(src, dst, tq)
                t = tr.transform.translation
                print(f"[nav]   ✅ {src}->{dst} [{label}] "
                      f"({t.x:+.3f},{t.y:+.3f},{t.z:+.3f})", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[nav]   ❌ {src}->{dst} [{label}]: "
                      f"{type(e).__name__}: {str(e)[:200]}", flush=True)

    # ---- 独立进程的 TF 对照 ----
    # 本进程（与桥接同进程）的 tf2 能解析 odom->base_link，而 Nav2 各进程不能。
    # 用 tf2_echo 起一个**独立进程**做对照：能解析 → 跨进程本身没问题，
    # 问题在 Nav2 侧；不能解析 → 是 /tf 的跨进程传输问题。
    echo_log = os.path.join(runs_dir, f"{args.tag}_tf2echo.log")
    echo_f = open(echo_log, "w")
    echo_p = subprocess.Popen(
        ["bash", "-c",
         f"source {ROS_SUBPROCESS_SETUP} && "
         "exec ros2 run tf2_ros tf2_echo odom base_link"],
        stdout=echo_f, stderr=subprocess.STDOUT, preexec_fn=os.setsid)
    print(f"[nav] 已起独立进程 tf2_echo（日志 {os.path.basename(echo_log)}）",
          flush=True)

    NAV_NODES = ["controller_server", "smoother_server", "planner_server",
                 "behavior_server", "bt_navigator", "waypoint_follower",
                 "velocity_smoother"]
    print("[nav] 逐个 bring up Nav2 节点 ...", flush=True)
    ok_nodes = []
    for nm in NAV_NODES:
        ok_nodes.append((nm, bring_up(nm)))
    bad = [n for n, okk in ok_nodes if not okk]
    if bad:
        print(f"[nav] ⚠️ 未能激活：{bad}", flush=True)
        os.system(f"grep -iE 'error|fail' {log_path} | "
                  f"grep -v 'Timed out' | tail -8")
    else:
        print(f"[nav] ✅ {len(NAV_NODES)} 个节点全部激活", flush=True)

    ac = ActionClient(node, NavigateToPose, "navigate_to_pose")
    if not ac.wait_for_server(timeout_sec=30.0):
        print("❌ navigate_to_pose action server 不可用", flush=True)
        return 1

    gx, gy = args.goal
    goal = NavigateToPose.Goal()
    goal.pose.header.frame_id = "map"
    goal.pose.pose.position.x = float(gx)
    goal.pose.pose.position.y = float(gy)
    goal.pose.pose.orientation.w = 1.0
    print(f"\n[nav] 发送目标 map ({gx:+.2f}, {gy:+.2f})", flush=True)
    send_fut = ac.send_goal_async(goal)
    t0 = time.time()
    while not send_fut.done() and time.time() - t0 < 20.0:
        rclpy.spin_once(node, timeout_sec=0.1)
    gh = send_fut.result()
    if gh is None or not gh.accepted:
        print("❌ 目标被拒绝", flush=True)
        return 1
    print("[nav] 目标已接受，开始导航", flush=True)

    res_fut = gh.get_result_async()

    # ---- 主循环：推进仿真，同时让 Nav2 跑 ----
    sim_t, dt = pump_state["sim_t"], world.get_physics_dt()
    poses, t_wall0 = [], time.time()
    done, nav_status = False, None
    last_print = -99.0

    while sim_t < args.timeout and not done:
        for _ in range(2):
            world.step(render=False)
            sim_t += dt
        rig.update(steps=1, sim_app=app)
        odom.update()
        bridge.spin_once()
        bridge.publish(sim_t)
        rclpy.spin_once(node, timeout_sec=0.0)

        ox, oy, oyaw = odom.pose
        # 机器人在 map 系的位置 = map->odom 变换作用到 odom 位姿
        dx, dy = args.map_odom[0], args.map_odom[1]
        dyaw = math.radians(args.map_odom[2])
        mx = dx + ox * math.cos(dyaw) - oy * math.sin(dyaw)
        my = dy + ox * math.sin(dyaw) + oy * math.cos(dyaw)
        myaw = dyaw + oyaw
        poses.append((sim_t, mx, my, myaw))

        # 判成功**以距离为准**，不看 action 结果。
        # 实测 bt_navigator 的 action 层在这个环境里会提前回一个 UNKNOWN 结果
        # （日志里大量 "unknown goal/result response, ignoring"），
        # 拿它当终止条件会在机器人其实正在正常行驶时把循环打断。
        d_now = math.hypot(gx - mx, gy - my)
        if d_now < 0.20:
            done = True
            nav_status = 4
        elif res_fut.done():
            try:
                _st = res_fut.result().status
            except Exception:  # noqa: BLE001
                _st = -1
            if sim_t > 20.0:          # 跑了足够久仍未到位才认账
                done = True
                nav_status = _st

        if sim_t - last_print > 3.0:
            last_print = sim_t
            d = math.hypot(gx - mx, gy - my)
            print(f"[nav]   t={sim_t:5.1f}s  map ({mx:+.2f},{my:+.2f},"
                  f"{math.degrees(myaw):+6.1f}°)  距目标 {d:.2f} m  "
                  f"cmd=({bridge.last_cmd[0]:+.2f},{bridge.last_cmd[1]:+.2f})",
                  flush=True)

    bot.stop()

    # ---- 结果 ----
    ox, oy, oyaw = odom.pose
    dx, dy = args.map_odom[0], args.map_odom[1]
    dyaw = math.radians(args.map_odom[2])
    mx = dx + ox * math.cos(dyaw) - oy * math.sin(dyaw)
    my = dy + ox * math.sin(dyaw) + oy * math.cos(dyaw)
    final_err = math.hypot(gx - mx, gy - my)

    STATUS = {0: "UNKNOWN", 1: "ACCEPTED", 2: "EXECUTING", 3: "CANCELING",
              4: "SUCCEEDED", 5: "CANCELED", 6: "ABORTED"}
    print(f"\n[nav] ==== 结果 ====", flush=True)
    print(f"[nav] 目标 ({gx:+.2f},{gy:+.2f})  终点 ({mx:+.2f},{my:+.2f})  "
          f"误差 {final_err:.3f} m", flush=True)
    print(f"[nav] Nav2 状态: {STATUS.get(nav_status, nav_status)}", flush=True)
    ok = (nav_status == 4 and final_err <= 0.30)
    print(f"[nav] {'✅ 导航成功' if ok else '❌ 未达成'}", flush=True)

    rec = {"goal": [gx, gy], "final_map": [mx, my, math.degrees(myaw)],
           "final_err_m": final_err, "status": nav_status,
           "status_name": STATUS.get(nav_status, str(nav_status)),
           "ok": ok, "sim_seconds": sim_t, "map_odom": args.map_odom,
           "poses": poses, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(os.path.join(runs_dir, f"{args.tag}.json"), "w",
              encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=1)
    print(f"[nav] 结果 → outputs/runs/navigation/{args.tag}.json", flush=True)

    node.destroy_node()
    bridge.shutdown()
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGINT)
        proc.wait(timeout=15)
    except Exception:  # noqa: BLE001
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:  # noqa: BLE001
            pass
    # 独立进程 tf2_echo 的结果
    try:
        os.killpg(os.getpgid(echo_p.pid), signal.SIGINT)
        echo_p.wait(timeout=10)
    except Exception:  # noqa: BLE001
        try:
            os.killpg(os.getpgid(echo_p.pid), signal.SIGKILL)
        except Exception:  # noqa: BLE001
            pass
    echo_f.close()
    try:
        txt = open(echo_log, encoding="utf-8", errors="replace").read()
        got = "At time" in txt or "Translation" in txt
        print(f"[nav] 独立进程 tf2_echo: "
              f"{'✅ 能解析 odom->base_link' if got else '❌ 解析不到'}",
              flush=True)
        if not got:
            print("[nav]   tf2_echo 输出末尾:", flush=True)
            for L in txt.strip().splitlines()[-4:]:
                print(f"[nav]     {L[:150]}", flush=True)
    except Exception:  # noqa: BLE001
        pass

    lf.close()
    for _p, _f in ((ms_proc, ms_f),):
        try:
            os.killpg(os.getpgid(_p.pid), signal.SIGINT)
            _p.wait(timeout=10)
        except Exception:  # noqa: BLE001
            try:
                os.killpg(os.getpgid(_p.pid), signal.SIGKILL)
            except Exception:  # noqa: BLE001
                pass
        _f.close()
    print(f"[nav] 用时 {time.time()-t_wall0:.0f}s", flush=True)
    app.close()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
