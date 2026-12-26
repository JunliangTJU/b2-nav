#!/usr/bin/env python3
"""
仓库场景导航 + 动态避障（实施文档 §7.3 步骤 3 / 5）

用法：
    scripts/isaac_python.sh scripts/run_nav2_warehouse.py
    scripts/isaac_python.sh scripts/run_nav2_warehouse.py --goal 9 0
    scripts/isaac_python.sh scripts/run_nav2_warehouse.py --no-obstacles   # 对照组

方案：**SLAM 地图 + Nav2**（默认） / 无图滚动代价地图（--no-map）

    地图模式：run_slam.py 建好的图交给 map_server 作 static_layer，
              全局坐标系 map，控制器用 Regulated Pure Pursuit。
              里程计在开局被 reset 到世界位姿，故 map ≈ 世界。
    无图模式：不用 map_server，全局代价地图跟着机器人滚动，
              全局坐标系 odom —— 仅作对照，实测会反复误判碰撞。

录像：
    --record outputs/videos/xxx.mp4
    左 = 机器人第一视角，右 = 场景内第三视角。
    无头模式同时保留车载 RGB-D、RTX 激光和跟随相机。

坐标约定：
    地图模式：里程计初始化到世界位姿，目标使用 map 系。
    无图模式：里程计 reset 到 (0,0,0)，odom +x = 世界 +y。

动态障碍：
    三个障碍物每步由脚本更新位姿（那是 §5.4 的运动学模型）。
    它们是真实碰撞体、激光能扫到，所以代价地图会自动把它们标进去；
    它们离开后，obstacle_layer 的 raytrace 清理会抹掉 —— 无需额外配置。

输出：
    outputs/runs/navigation/<tag>.json
    outputs/runs/navigation/<tag>_traj.png
"""

import argparse
from contextlib import ExitStack
from copy import deepcopy
import json
import math
import os
import shlex
import signal
import subprocess
import sys
import time

import numpy as np
import yaml

PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
sys.path.insert(0, PROJECT_ROOT)
ROS_SUBPROCESS_SETUP = shlex.quote(os.path.join(PROJECT_ROOT, "scripts", "ros_subprocess.bash"))

from brain import NavigationAgent, UnsupportedInstruction
from brain.defaults import DEFAULT_PPO_POLICY, DEFAULT_VLM_BACKEND
from brain.mission import Mission
from vlm.client import InferenceClient
from vlm.deepseek import DEFAULT_MODEL as DEEPSEEK_DEFAULT_MODEL
from vlm.openai_compatible import DEFAULT_MODEL as API_DEFAULT_MODEL

VLM_MODELS = {"qwen": "Qwen3-VL-4B-Instruct", "api": API_DEFAULT_MODEL,
              "deepseek": DEEPSEEK_DEFAULT_MODEL}
NAV2_PARAMS = os.path.join(PROJECT_ROOT,
                           "configs/navigation/nav2_params_warehouse.yaml")
NAV2_PARAMS_MAP = os.path.join(
    PROJECT_ROOT, "configs/navigation/nav2_params_warehouse_map.yaml")
SCENE_CFG = os.path.join(PROJECT_ROOT, "configs/scenes/warehouse_nav.yaml")


def navigation_scene(snapshot, map_override, crossing_enabled, controller):
    """Keep scoring annotations out of all runtime scene and planner inputs."""
    config = {key: value for key, value in snapshot.items() if key != "validation"}
    mode = (config.get("forklift_crossing") or {}).get("mode")
    mission_scene = mode in ("revisit", "detour")
    mission_mode = mode if crossing_enabled and mission_scene else None
    if mission_mode and controller != "ppo":
        raise ValueError("复访和绕行场景的动态叉车需要 --controller ppo，暂不支持 RPP")
    if map_override is None:
        map_override = config["scene"].get("map") if mission_scene else "outputs/maps/wh_map.yaml"
        if not map_override:
            raise ValueError("场景未配置 scene.map，请用 --map 指定对应地图")
    return config, map_override, mission_mode


def active_ppo_path(execution):
    """Match the current submission to the PPO client, even during the first pump."""
    if execution is None or execution.backend != "ppo" or execution.state["state"] not in (
            "SUBMITTING", "EXECUTING"):
        return False
    client = execution.client
    handle = client.handle
    if (not client.bridge.motion_enabled or handle is None or not handle.accepted
            or handle.result.done() or client.path is None or len(client.path) < 2):
        return False
    # send_goal_async clears path, creates a fresh handle and immediately returns
    # a ready Future. NavigationExecution.handle is filled only after pump returns.
    sent = execution.sent
    return (sent is not None and sent.done() and not sent.cancelled()
            and sent.exception() is None and sent.result() is handle
            and client.plan_started >= execution.state["started_sim_time"])


def advance_mission_forklift(crossing, now, step, robot, execution):
    """Drive the scene from the current physical sample, without feeding it to PPO."""
    has_plan = step == 2 and active_ppo_path(execution)
    events = crossing.data["events"]
    previous = len(events)
    crossing.advance(now, step=step, robot=robot, has_plan=has_plan)
    if has_plan:
        for event in events[previous:]:
            event.update(navigation_task_id=execution.state["task_id"],
                         plan_id=execution.client.plan_id, path_points=len(execution.client.path))


def forklift_caption(crossing, elapsed):
    if elapsed < crossing.delay:
        return "等待横穿"
    mode = crossing.data.get("mode")
    if mode in ("revisit", "detour"):
        return {"ready": "待命", "crossing": "驶入主道" if mode == "detour" else "横穿中",
                "blocked": "占道作业", "reversing": "倒车退回", "returned": "已退回",
                "parked": "已停靠"}[crossing.phase]
    return "横穿中" if elapsed < crossing.total_T else "已驶过"


def check_existing_nav():
    """检测同域遗留进程，避免误杀用户的其他 ROS 任务。"""
    keys = ("nav2_", "navigation_launch.py", "localization_launch.py")
    out = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True,
                         encoding="utf-8", errors="replace", check=True).stdout
    found = []
    for line in out.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) != 2 or not parts[0].isdigit():
            continue
        command = parts[1].split()
        if (any(token.startswith(("/opt/ros/", os.environ.get("VLN_ROS_PREFIX", "/opt/ros/humble") + "/")) for token in command[:2])
                and any(k in parts[1] for k in keys)):
            # 无法读环境时保守报冲突；不同 ROS 域不互相干扰。
            try:
                with open(f"/proc/{parts[0]}/environ", "rb") as f:
                    env = dict(item.split(b"=", 1) for item in f.read().split(b"\0") if b"=" in item)
                if env.get(b"ROS_DOMAIN_ID", b"0").decode() != os.environ.get("ROS_DOMAIN_ID", "0"):
                    continue
            except OSError:
                pass
            found.append(parts[0])
    if found:
        raise RuntimeError("发现同 ROS 域导航进程，请先结束对应任务或设置独立 ROS_DOMAIN_ID：" + ", ".join(found))


def stop_owned_lifecycle(proc):
    out = subprocess.run(["ps", "-eo", "pid,pgid,args"], capture_output=True,
                         encoding="utf-8", errors="replace", check=True).stdout
    for line in out.splitlines():
        parts = line.split(None, 2)
        if (len(parts) == 3 and parts[0].isdigit() and parts[1] == str(proc.pid)
                and "/nav2_lifecycle_manager/lifecycle_manager" in parts[2]):
            try:
                os.kill(int(parts[0]), signal.SIGTERM)
            except ProcessLookupError:
                pass


def build_map_params(map_yaml, out_path):
    """把地图绝对路径写进参数文件。

    ⚠️ 不能指望 launch 的 map:= 注入：一旦同时给了 params_file，
    map_server 的 yaml_filename 注入就失效（见 manifest 的
    nav2_params_file_drops_yaml_filename），map_server 会以
    "parameter 'yaml_filename' is not initialized" 在 configure 阶段挂掉。
    """
    import yaml as _y
    with open(NAV2_PARAMS_MAP, encoding="utf-8") as f:
        cfg = _y.safe_load(f)
    cfg.setdefault("map_server", {}).setdefault("ros__parameters", {})[
        "yaml_filename"] = map_yaml
    with open(out_path, "w", encoding="utf-8") as f:
        _y.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    return out_path


def launch_map_server(map_yaml, log_path):
    script = (
        f"source {ROS_SUBPROCESS_SETUP} && "
        "exec ros2 run nav2_map_server map_server --ros-args "
        f"-p yaml_filename:={shlex.quote(map_yaml)} -p use_sim_time:=true "
        "-p topic_name:=map -p frame_id:=map"
    )
    f = open(log_path, "w")
    p = subprocess.Popen(["bash", "-c", script], stdout=f,
                         stderr=subprocess.STDOUT, start_new_session=True)
    return p, f


def launch_nav2(log_path, params_path):
    # 清 PYTHONPATH（否则 ros2 launch 找不到 lark）、autostart=false（发现竞态）
    script = (
        f"source {ROS_SUBPROCESS_SETUP} && "
        "exec ros2 launch nav2_bringup navigation_launch.py "
        f"params_file:={shlex.quote(params_path)} use_sim_time:=true autostart:=false"
    )
    f = open(log_path, "w")
    p = subprocess.Popen(["bash", "-c", script], stdout=f,
                         stderr=subprocess.STDOUT, start_new_session=True)
    return p, f


def run(resources, report):
    ap = argparse.ArgumentParser()
    ap.add_argument("--goal", nargs=2, type=float, default=None,
                    help="目标点。地图模式用 map 系（≈世界），无图模式用 odom 系")
    ap.add_argument("--detour-probe", action="store_true",
                    help="P3 独立受阻测试，去往 --goal 后回到起始观察位")
    ap.add_argument("--semantic-color", help="识别并接近指定颜色标记，例如 red/blue/green")
    ap.add_argument("--instruction", help="自然语言导航指令，推荐通过 run_language_navigation.py 启动")
    ap.add_argument("--multi-step", action="store_true")
    ap.add_argument("--vlm-backend", choices=VLM_MODELS, default=None)
    ap.add_argument("--vlm-model", default=None)
    ap.add_argument("--vlm-endpoint", default="http://127.0.0.1:8008")
    ap.add_argument("--vlm-timeout", type=float, default=60.0)
    ap.add_argument("--scene-config", default=None)
    ap.add_argument("--controller", choices=("rpp", "ppo"), default=None)
    ap.add_argument("--ppo-policy", default=DEFAULT_PPO_POLICY)
    ap.add_argument("--ppo-lookahead", type=float, default=1.2)
    ap.add_argument("--active-search", action="store_true", help="目标缺失时基于地图与任务记忆主动搜索")
    ap.add_argument("--tag", default="warehouse_nav")
    ap.add_argument("--timeout", type=float, default=180.0, help="仿真时间上限")
    ap.add_argument("--no-obstacles", action="store_true",
                    help="不放动态障碍（对照组）")
    ap.add_argument("--crossing-forklift", action="store_true", help="在第二段行驶时让叉车横穿")
    ap.add_argument("--no-map", action="store_true",
                    help="不用 SLAM 地图（退回无图滚动代价地图）")
    ap.add_argument("--map", help="地图路径。复访和绕行场景默认使用场景配置中的地图")
    ap.add_argument("--record", default=None,
                    help="录制视频到该路径（如 outputs/videos/wh_nav.mp4）")
    ap.add_argument("--headless", action="store_true", help="无窗口渲染，可结合 --record 录制双视角")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--no-progress-timeout", type=float, default=30.0)
    ap.add_argument("--cancel-after", type=float, default=None,
                    help="目标提交后指定仿真秒数主动取消，用于接口验证")
    ap.add_argument("--test-fault", choices=("immobilize", "drop-odom-tf"),
                    help="仅用于验收：锁止驱动或停止动态里程计 TF 发布")
    ap.add_argument("--fault-after", type=float, default=3.0,
                    help="接受目标后经过多少仿真秒注入故障")
    args = ap.parse_args()
    # 坐标和颜色任务不启用语言模型。语言模式由启动器提供本次回环令牌。
    if args.instruction and not args.vlm_backend:
        args.vlm_backend = DEFAULT_VLM_BACKEND
    # 坐标导航和颜色基线保持 RPP。语言导航默认使用 PPO V2。
    args.controller = args.controller or ("ppo" if args.instruction else "rpp")
    if args.multi_step and not args.instruction:
        ap.error("--multi-step 需要自然语言指令")
    gateway_token = os.environ.pop("VLN_GATEWAY_TOKEN", None)
    cloud = args.vlm_backend in ("api", "deepseek")
    if cloud and (not args.instruction or not gateway_token):
        ap.error(f"{args.vlm_backend} 需通过 scripts/run_language_navigation.py 启动")
    if args.instruction:
        args.vlm_model = args.vlm_model or VLM_MODELS[args.vlm_backend]
        backend = InferenceClient(args.vlm_endpoint, token=gateway_token if cloud else None)
        report["brain"] = dict(backend=args.vlm_backend, model=args.vlm_model, multi_step=args.multi_step,
                               active_search=args.active_search, state="STARTUP")

    if args.instruction is not None and (not args.instruction.strip() or len(args.instruction) > 2000):
        ap.error("自然语言指令不能为空，且不能超过 2000 字符")
    if args.semantic_color is not None and not args.semantic_color.strip():
        ap.error("目标颜色不能为空")
    if args.active_search and not args.instruction:
        ap.error("主动搜索需要自然语言指令")
    semantic_mode = bool(args.semantic_color or args.instruction)
    if args.semantic_color and args.instruction:
        ap.error("--instruction 与 --semantic-color 只能选择一个")
    if not math.isfinite(args.vlm_timeout) or args.vlm_timeout <= 0:
        ap.error("VLM 超时必须为有限正数")
    if (args.timeout <= 0 or args.no_progress_timeout <= 0 or args.fps <= 0
            or not math.isfinite(args.timeout)
            or not math.isfinite(args.no_progress_timeout)
            or (args.cancel_after is not None and
                (not math.isfinite(args.cancel_after) or args.cancel_after < 0))
            or not math.isfinite(args.fault_after) or args.fault_after < 0
            or (args.goal and not all(math.isfinite(v) for v in args.goal))):
        ap.error("时间和帧率必须有效，目标必须是有限坐标")

    if semantic_mode and (args.no_map or args.goal):
        ap.error("语义接近使用地图，不能同时指定 --goal/--no-map")

    runs_dir = os.path.join(PROJECT_ROOT, "outputs/runs/navigation")
    os.makedirs(runs_dir, exist_ok=True)
    report["path"] = os.path.join(runs_dir, f"{args.tag}.json")
    report["goal"] = args.goal
    report["stage"] = "STARTUP"
    report["headless"] = args.headless

    use_map = not args.no_map
    if args.controller == "ppo" and not use_map:
        ap.error("PPO uses a static occupancy map and NavFn global planning")
    if not math.isfinite(args.ppo_lookahead) or args.ppo_lookahead <= .3:
        ap.error("PPO lookahead must be finite and larger than .3m")
    report["controller"] = args.controller
    scene_config = args.scene_config or ("configs/scenes/warehouse_semantic.yaml" if semantic_mode else SCENE_CFG)
    with open(os.path.join(PROJECT_ROOT, scene_config), encoding="utf-8") as stream:
        snapshot = yaml.safe_load(stream)
    if args.crossing_forklift and (args.no_obstacles or not (args.multi_step or args.detour_probe) or 'forklift_crossing' not in snapshot):
        ap.error("横穿叉车需要启用动态障碍、顺序任务及带 forklift_crossing 的场景")
    try:
        scfg, map_path, mission_mode = navigation_scene(snapshot, args.map, args.crossing_forklift, args.controller)
    except ValueError as exc:
        ap.error(str(exc))
    if args.detour_probe and (mission_mode != "detour" or not args.goal or semantic_mode):
        ap.error("独立受阻测试需要绕行场景、--crossing-forklift 及 --goal")
    sc = scfg["scene"]
    report["scene_config_path"] = scene_config
    report["scene_config_snapshot"] = snapshot
    map_yaml = os.path.join(PROJECT_ROOT, map_path)
    if use_map and not os.path.isfile(map_yaml):
        print(f"❌ 地图不存在: {map_yaml}（请生成 {sc['id']} 的地图或通过 --map 指定）",
              flush=True)
        return 2
    params_path = (NAV2_PARAMS_MAP if use_map else NAV2_PARAMS)
    goal_frame = "map" if use_map else "odom"
    if args.goal is None and not semantic_mode:
        # 地图模式：目标写世界坐标（建图时 map 系≈世界系）。
        # 无图模式：odom 的 +x 是机器人初始朝向，所以 (9,-1.5)。
        # ⚠️ 无图模式下不要用 (9,0)：那对应世界 (4,9)，正好落在 oncoming
        # 障碍物的巡逻线上，目标会被反复穿过、难以判定到达。
        args.goal = [5.5, 9.0] if use_map else [9.0, -1.5]

    report["goal"] = args.goal
    print("[nav] 检查同域导航进程 ...", flush=True)
    check_existing_nav()

    from isaacsim.simulation_app import SimulationApp

    from sim.offscreen import simulation_config, suspend_viewport
    uses_depth = False
    if args.controller == "ppo":
        policy_dir = os.path.dirname(os.path.dirname(os.path.join(PROJECT_ROOT, args.ppo_policy)))
        with open(os.path.join(policy_dir, "policy_contract.json"), encoding="utf-8") as stream:
            uses_depth = json.load(stream).get("version") == 3
    if mission_mode == "detour" and not uses_depth:
        ap.error("持续封路监测需要带深度图的 PPO V3 策略")
    with_camera = bool(args.record or semantic_mode or uses_depth)
    render_config = simulation_config(args.headless, with_camera=with_camera)
    report["render_config"] = render_config
    app = SimulationApp(render_config)
    if args.headless:
        suspend_viewport()
    resources.callback(app.close)

    import omni.timeline
    from isaacsim.core.api import World
    from isaacsim.core.utils.stage import add_reference_to_stage

    from sim.dynamic_obstacle import KinematicObstacle
    from sim.odometry import WheelOdometry
    from sim.robot_factory import RobotFactory
    from sim.ros2_bridge import Ros2Bridge
    from sim.sensor_setup import SensorRig

    with open(os.path.join(PROJECT_ROOT, "configs/runtime_manifest.yaml"),
              encoding="utf-8") as f:
        mf = yaml.safe_load(f)
    root = mf["simulation"]["asset_root"]
    scene = mf["assets"]["scenes"][sc["id"]]

    print(f"[nav] 加载场景 {sc['id']} ...", flush=True)
    world = World(stage_units_in_meters=1.0)
    add_reference_to_stage(usd_path=root + scene["path"],
                           prim_path="/World/Environment")
    bot = RobotFactory.load(world, spawn_translate=sc["spawn"])
    if scfg.get("semantic_targets"):
        import omni.usd
        from sim.semantic_targets import create_semantic_targets
        create_semantic_targets(omni.usd.get_context().get_stage(), scfg)
    if scfg.get("warehouse_props"):
        import omni.usd
        from sim.warehouse_layout import create_warehouse_layout
        create_warehouse_layout(omni.usd.get_context().get_stage(), scfg, root)
    crossing = None
    if args.crossing_forklift:
        if mission_mode:
            from sim.mission_forklift import MissionForklift
            crossing = MissionForklift(scfg['forklift_crossing'], root, sc['floor_z'])
        else:
            from sim.forklift_crossing import ForkliftCrossing
            crossing = ForkliftCrossing(scfg['forklift_crossing'], root, sc['floor_z'])
        resources.callback(crossing.close)
        report['forklift_crossing'] = crossing.data
        print('[crossing] Loaded forklift', crossing.data['collision_shapes'], flush=True)
    world.reset()
    # 录制时必须开相机；Nav2 必须开激光。
    rig = SensorRig.attach(with_camera=with_camera, with_lidar=True,
                           with_imu=False, sim_app=app, world=world, camera_mount=sc.get("camera_mount"))
    if with_camera and rig.camera is None:
        raise RuntimeError("当前导航或录像需要可用 RGB-D 相机")
    omni.timeline.get_timeline_interface().play()
    print("[nav] 预热 ...", flush=True)
    rig.update(steps=260, sim_app=app)

    # ---- 机器人转到场景配置朝向，然后初始化里程计 ----
    rp, _ = bot.art.get_world_pose()
    spawn_w = (float(rp[0]), float(rp[1]))
    bot.art.set_world_pose(
        position=np.array([spawn_w[0], spawn_w[1], float(rp[2])]),
        orientation=np.array([math.cos(math.radians(sc.get("initial_yaw_deg", 90.0)) / 2), 0, 0,
                              math.sin(math.radians(sc.get("initial_yaw_deg", 90.0)) / 2)]))
    for _ in range(60):
        world.step(render=False)
    rig.update(steps=60, sim_app=app)
    rp2, _ = bot.art.get_world_pose()
    print(f"[nav] 机器人落稳于 {np.round([float(v) for v in rp2],3)}，朝配置方向",
          flush=True)

    odom = WheelOdometry(bot)
    if use_map:
        # ⚠️ 必须和 run_slam.py 建图时一致：建图把里程计 reset 到**世界位姿**，
        # 所以 map 系 ≈ 世界系。这里若 reset 成 (0,0,0)，map 与 odom 就对不上，
        # 目标点会整体偏移。
        rq0 = bot.art.get_world_pose()[1]
        yaw_w = math.atan2(2 * (float(rq0[0]) * float(rq0[3])
                                + float(rq0[1]) * float(rq0[2])),
                           1 - 2 * (float(rq0[2]) ** 2 + float(rq0[3]) ** 2))
        odom.reset(float(rp2[0]), float(rp2[1]), yaw_w)
        print(f"[nav] 里程计 reset 到世界位姿 ({float(rp2[0]):+.2f},"
              f"{float(rp2[1]):+.2f},{math.degrees(yaw_w):+.0f}°)"
              f" —— 与建图一致，map 系≈世界系", flush=True)
    else:
        odom.reset(0.0, 0.0, 0.0)
        print("[nav] 里程计已归零（odom +x = 世界 +y）", flush=True)

    obstacles = []
    if crossing is not None:
        obstacles.append({"ob": crossing, "cfg": scfg['forklift_crossing']})
    elif not args.no_obstacles:
        for i, oc in enumerate(scfg.get("dynamic_obstacles", [])):
            ob = KinematicObstacle(
                prim_path=f"/World/DynamicObstacles/obs_{i}",
                size=oc["size"], waypoints=oc["waypoints"],
                speed_mps=oc["speed_mps"], floor_z=sc["floor_z"],
                dwell_s=oc.get("dwell_s", 0.0),
                initial_delay_s=oc.get("initial_delay_s", 0.0),
                loop=oc.get("loop", True), color=tuple(oc["color"]))
            obstacles.append({"ob": ob, "cfg": oc})
            print(f"[nav]   障碍物 {oc['behavior']}: {oc['waypoints']} "
                  f"@ {oc['speed_mps']} m/s", flush=True)
    else:
        print("[nav] 对照组：不放动态障碍", flush=True)

    # ---------------------------------------------------------------- 录制
    rec = {"ff": None, "cam3": None, "n": 0, "font": None, "small": None,
           "last_t": 0.0, "fps": int(args.fps), "acc": 0.0, "yaw": None,
           "robot_px": (np.zeros(3), 0.0)}
    capture = None
    if args.record:
        out_path = os.path.join(PROJECT_ROOT, args.record)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        if uses_depth and (args.instruction or args.detour_probe):
            from navigation.demo_trace import DemoTrace
            capture = DemoTrace(report["path"], out_path, args.fps)
            report["recorder"] = capture
        from sim.demo_camera import make_camera, move_camera
        # 第三视角用**跟随式真实相机**：它是一台真的放在场景里的相机 prim，
        # 每帧挪到机器人后方 3.2 m、高 1.9 m，看向前方 1.8 m。
        # 固定机位试过：机器人开到 9 m 外只剩十几个像素，画面里根本看不见。
        camera_yaw = math.radians(sc.get("initial_yaw_deg", 90.0))
        camera_forward = np.array([math.cos(camera_yaw), math.sin(camera_yaw), 0.0])
        camera_spawn = np.array([sc["spawn"][0], sc["spawn"][1], 0.0])
        rec["cam3"] = make_camera("/World/DemoCamThird",
                                  camera_spawn - sc.get("third_camera_distance_m", 3.2) * camera_forward + [0, 0, 1.9],
                                  camera_spawn + 1.8 * camera_forward + [0, 0, .35])
        from PIL import ImageFont
        CJK = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
        LAT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
        _fp = CJK if os.path.isfile(CJK) else LAT
        rec["font"] = ImageFont.truetype(_fp, 15)
        rec["small"] = ImageFont.truetype(_fp, 13)
        rec["ff"] = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error",
             "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x480",
             "-r", str(args.fps), "-i", "-",
             "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
             "-crf", "20", "-preset", "medium", "-movflags", "+faststart", out_path],
            stdin=subprocess.PIPE)
        resources.callback(close_video, rec["ff"])
        if capture:
            report["encoder"] = rec["ff"]
        print(f"[nav] 录制 → {args.record}", flush=True)

    if args.headless and with_camera:
        # 预热新增的跟随相机，运动前确认所有需要的渲染产品实际有数据。
        from sim.offscreen import verify_streams
        verify_streams(app, rig, rec.get("cam3") if args.record else None)
        print("[nav] 无头模式传感器检查通过", flush=True)

    def write_frame(d_goal, kind="live"):
        """抓一帧：左=机器人第一视角，右=第三视角。"""
        from PIL import Image, ImageDraw
        rgb1 = rig.get_rgb()
        rgb3 = rec["cam3"].get_rgb()
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        blank[:] = (18, 18, 17)
        rgb1 = rgb1 if (rgb1 is not None and rgb1.size) else blank
        rgb3 = rgb3 if (rgb3 is not None and rgb3.size) else blank
        img = Image.fromarray(np.concatenate([rgb1, rgb3], axis=1))
        dr = ImageDraw.Draw(img)
        dr.rectangle([0, 0, 640, 26], fill=(0, 0, 0))
        dr.rectangle([640, 0, 1280, 26], fill=(0, 0, 0))
        dr.text((10, 4), "机器人第一视角", font=rec["font"], fill=(255, 255, 120))
        title = "第三视角 · VLM + PPO" if args.controller == "ppo" else "第三视角（场景内相机）"
        if uses_depth:
            title = "跟随视角 · " + ("云端 VLM + " if args.vlm_backend in ("api", "deepseek") else "") + "PPO V3"
            iteration = report["ppo"].get("checkpoint_iteration")
            if iteration is not None:
                title += f" · 第 {iteration} 轮"
        dr.text((650, 4), title, font=rec["font"],
                fill=(255, 255, 120))
        if args.instruction:
            dr.rectangle([0, 26, 1280, 54], fill=(0, 0, 0))
            dr.text((10, 31), "指令：" + args.instruction, font=rec["small"], fill=(255, 255, 255))
            stage = semantic_task.data["state"] if semantic_task else "OBSERVE"
            captions = {"OBSERVE": "观察目标", "NAVIGATE": "正在前往目标", "VERIFY": "停车后确认目标",
                        "SUCCEEDED": "已到达并确认目标", "FAILED": "任务未完成",
                        "SEARCH_OBSERVE": "搜索：观察中，目标尚未定位", "SEARCH_MOVE": "搜索：移动至新观察点"}
            label = "已识别目标，即将出发" if stage == "NAVIGATE" and not bridge.motion_enabled else captions.get(stage, stage)
            if semantic_task and semantic_task.data.get("step_count", 1) > 1:
                data = semantic_task.data
                label = f"{data['step_index']}/{data['step_count']} {data['task_spec']['target_description'][:12]} · {label}"
            dr.text((780, 31), label, font=rec["small"], fill=(255, 255, 120))
            if semantic_task and not bridge.motion_enabled:
                observed = semantic_task.data["verification"] or semantic_task.data["initial"]
                if observed and len(observed[-1]["matches"]) == 1:
                    box = observed[-1]["matches"][0]["bbox_xywh"]
                    bx, by, bw, bh = box
                    dr.rectangle([bx, by, bx + bw, by + bh], outline=(255, 220, 60), width=2)
        if semantic_task and "search" in semantic_task.data:
            memory = semantic_task.data["search"]
            dr.rectangle([650, 57, 1279, 82], fill=(0, 0, 0))
            dr.text((655, 60), f"任务记忆：已观察 {len(memory['observations'])} 处 / 移动 {len(memory['navigation_legs'])} 次", font=rec["small"], fill=(150, 220, 255))
        # 在第三视角上标出机器人本体（太小，不标会找不到）
        try:
            from sim.demo_camera import project_world_to_pixel
            rp_, _ = rec["robot_px"]
            uv = project_world_to_pixel(rec["cam3"], [rp_ + [0, 0, 0.08]])[0]
            u, v = int(round(uv[0])) + 640, int(round(uv[1]))
            if 0 <= u - 640 < 640 and 0 <= v < 480:
                dr.ellipse([u - 13, v - 13, u + 13, v + 13],
                           outline=(255, 220, 60), width=2)
                dr.text((u + 16, v - 7), "机器人", font=rec["small"],
                        fill=(255, 220, 60))
        except Exception:
            pass
        # 在第三视角上标出目标点
        try:
            from sim.demo_camera import project_world_to_pixel
            uv = project_world_to_pixel(rec["cam3"], [(gx, gy, 0.4)])[0]
            u, v = int(round(uv[0])) + 640, int(round(uv[1]))
            if 0 <= u - 640 < 640 and 0 <= v < 480:
                for rr in range(7, 10):
                    dr.ellipse([u - rr, v - rr, u + rr, v + rr],
                               outline=(27, 175, 122), width=2)
                marker_label = "观察点" if semantic_task and semantic_task.data["state"].startswith("SEARCH") else "目标"
                dr.text((u + 12, v - 6), marker_label, font=rec["small"],
                        fill=(27, 175, 122))
        except Exception:
            pass
        dr.rectangle([0, 480 - 52, 260, 480], fill=(0, 0, 0))
        dr.text((10, 480 - 48), f"仿真 {st['sim_t']:5.1f} s", font=rec["small"],
                fill=(235, 235, 230))
        distance_label = "尚未发现目标" if d_goal is None else f"距当前导航点 {d_goal:.2f} m"
        dr.text((10, 480 - 30), distance_label, font=rec["small"],
                fill=(235, 235, 230))
        if crossing is not None and crossing.start_time is not None:
            t = st["sim_t"] - crossing.start_time
            state = forklift_caption(crossing, t)
            gap = crossing.data["samples"][-1][6] if crossing.data["samples"] else None
            if gap is not None:
                dr.rectangle([905,428,1280,480], fill=(0,0,0))
                dr.text((916,432), f"叉车{state}   ·   轮廓净距 {gap:.2f} m", font=rec["font"],
                        fill=(255,205,98) if t<crossing.total_T else (172,224,215))
                dr.text((916,455), f"机器人指令   {bridge.last_cmd[0]:.2f} m/s    {bridge.last_cmd[1]:+.2f} rad/s",
                        font=rec["small"], fill=(240,240,240))
        rec["ff"].stdin.write(np.asarray(img, dtype=np.uint8).tobytes())
        if capture:
            def rendering_frame(camera):
                return int(camera.get_current_frame(clone=False).get("rendering_frame") or 0)
            samples = crossing.data["samples"] if crossing is not None else []
            capture.frame(rec["n"], st["sim_t"], st["frames"], rendering_frame(rig.camera),
                          kind, list(odom.pose), bridge.last_cmd, [float(bridge.v), float(bridge.w)],
                          len(samples) - 1 if samples else None, rendering_frame(rec["cam3"]))
        rec["n"] += 1

    bridge = Ros2Bridge(bot, rig, odom, None, odom_topic="/odom",
                        publish_odom_tf=True, publish_static_tf=True,
                        clock_lag_s=0.5, velocity_source="ppo" if args.controller == "ppo" else "ros")
    resources.callback(bridge.shutdown)
    resources.callback(bridge.set_motion_enabled, False)
    print("[nav] ROS2 桥接已启动", flush=True)

    import rclpy
    from rclpy.node import Node
    from rclpy.parameter import Parameter

    try:
        rclpy.init()
    except RuntimeError:
        pass
    node = Node("nav_wh_runner",
                parameter_overrides=[Parameter("use_sim_time", value=True)])

    resources.callback(node.destroy_node)
    from rclpy.executors import SingleThreadedExecutor
    runner_executor = SingleThreadedExecutor()
    runner_executor.add_node(node)
    resources.callback(runner_executor.shutdown)

    dt = world.get_physics_dt()
    st = {"sim_t": 0.0, "frames": 0}
    from navigation.testing import NavigationFault
    test_fault = NavigationFault(args.test_fault, args.fault_after)
    control = {"client": None, "step": 0}
    execution = None

    def pump(seconds_wall):
        """推进仿真并发布；障碍物必须每步更新，否则它们会静止。"""
        t_end = time.time() + seconds_wall
        while time.time() < t_end:
            # ⚠️ 只能用一条推进路径。
            # world.step() 与 app.update() **各自**都会前进一个物理步；
            # 两个都调 = 每秒走两步，而 st["sim_t"] 只加一次 ——
            # 实测机器人以 2.002× 指令速度运动（指令 0.2 → 实际 0.40 m/s）。
            # Nav2 以为车是 0.25 m/s，刹车距离和碰撞预测就全差一倍，
            # 表现为撞上运动障碍、到点前过冲、停在离目标 0.2 m 处。
            st["sim_t"] += dt
            test_fault.update(st["sim_t"], bridge, odom.pose)
            for o in obstacles:
                if o["ob"] is crossing and mission_mode:
                    advance_mission_forklift(crossing, st["sim_t"], control["step"], bot.pose(), execution)
                elif o["ob"] is crossing:
                    crossing.advance(st["sim_t"])
                else:
                    o["ob"].update(st["sim_t"])
            rig.update(steps=1, sim_app=app)
            odom.update()
            bridge.spin_once()
            bridge.publish(st["sim_t"])
            # TF、clock、action 与服务共用此节点，每步需消费多个就绪回调。
            # 只 spin 一次会积压 TF，使定位监测误报数据过期。
            for _ in range(8):
                runner_executor.spin_once(timeout_sec=0.0)
            if control["client"] is not None:
                control["client"].tick(st["sim_t"], odom.pose)
            if crossing is not None and crossing.start_time is not None:
                crossing.observe(st["sim_t"], bot.pose(), bridge.last_cmd)
            st["frames"] += 1
            # Sample inside the physics loop. A long pump must not batch several
            # output frames against just the final sensor reading and command.
            if capture and (capture.leg_id is not None or
                            (args.active_search and capture.phase in ("initial", "verification", "instruction"))):
                rec["acc"] += dt * rec["fps"]
                if rec["acc"] >= 1 - 1e-9:
                    n = int(rec["acc"] + 1e-9)
                    rec["acc"] -= n
                    record_step(None if gx is None else math.hypot(gx-odom.x, gy-odom.y), n)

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
        return f.result().current_state.id if f.done() else None

    def bring_up(name, timeout=30.0):
        stt = get_state(name)
        if stt == State.PRIMARY_STATE_ACTIVE:
            print(f"[nav]   {name} 已是 active", flush=True)
            return True
        c = node.create_client(ChangeState, f"/{name}/change_state")
        if not c.wait_for_service(timeout_sec=15.0):
            print(f"[nav]   ❌ 找不到 /{name}/change_state", flush=True)
            return False
        if stt not in (None, State.PRIMARY_STATE_UNCONFIGURED):
            req = ChangeState.Request()
            req.transition.id = Transition.TRANSITION_CLEANUP
            f = c.call_async(req)
            t = time.time()
            while not f.done() and time.time() - t < timeout:
                pump(0.15)
        for tid, tname in ((Transition.TRANSITION_CONFIGURE, "configure"),
                           (Transition.TRANSITION_ACTIVATE, "activate")):
            req = ChangeState.Request()
            req.transition.id = tid
            f = c.call_async(req)
            t = time.time()
            while not f.done() and time.time() - t < timeout:
                pump(0.15)
            ok = bool(f.done() and f.result().success)
            print(f"[nav]   {name}.{tname} -> {ok}", flush=True)
            if not ok:
                return False
        return True

    # ---- 静态 map->odom ----
    # 建图时里程计被 reset 到世界位姿，所以 map 系 ≈ 世界系，静态变换取单位阵。
    if use_map:
        from geometry_msgs.msg import TransformStamped
        from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSProfile,
                               ReliabilityPolicy)
        from tf2_msgs.msg import TFMessage
        qos_static = QoSProfile(depth=1,
                                durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                reliability=ReliabilityPolicy.RELIABLE,
                                history=HistoryPolicy.KEEP_LAST)
        pub_static = node.create_publisher(TFMessage, "/tf_static", qos_static)
        _m = TransformStamped()
        _m.header.frame_id = "map"
        _m.child_frame_id = "odom"
        _m.transform.rotation.w = 1.0
        _tf = TFMessage()
        _tf.transforms = [_m]
        for _ in range(3):
            pub_static.publish(_tf)
            time.sleep(0.05)
        print("[nav] 已发布静态 map->odom（单位阵）", flush=True)

        print("[nav] 启动 map_server ...", flush=True)
        ms_log = os.path.join(runs_dir, f"{args.tag}_mapserver.log")
        ms_proc, ms_f = launch_map_server(map_yaml, ms_log)
        resources.callback(ms_f.close)
        resources.callback(stop_process, ms_proc)
        pump(8.0)
        if not bring_up("map_server"):
            print("❌ map_server 起不来", flush=True)
            return 1

    params_path = (build_map_params(map_yaml, os.path.join(runs_dir, f"{args.tag}_nav_params.yaml"))
                   if use_map else NAV2_PARAMS)
    log_path = os.path.join(runs_dir, f"{args.tag}_nav2.log")
    print(f"[nav] 启动 Nav2 栈（{'地图' if use_map else '无图'}）...", flush=True)
    proc, lf = launch_nav2(log_path, params_path)
    resources.callback(lf.close)
    resources.callback(stop_process, proc)
    resources.callback(bridge.set_motion_enabled, False)
    pump(16.0)
    if proc.poll() is not None:
        print("❌ navigation_launch 启动即退出：", flush=True)
        with open(log_path, encoding="utf-8", errors="replace") as log:
            print("".join(log.readlines()[-25:]))
        return 1

    # 自带 lifecycle manager 会在发现完成前抢跑、把状态搅乱（见 manifest）
    stop_owned_lifecycle(proc)
    pump(2.0)

    NAV_NODES = ["controller_server", "smoother_server", "planner_server",
                 "behavior_server", "bt_navigator", "waypoint_follower",
                 "velocity_smoother"]
    bad = [n for n in NAV_NODES if not bring_up(n)]
    if bad:
        print(f"[nav] ⚠️ 未能激活：{bad}", flush=True)
        return 1
    else:
        print(f"[nav] ✅ {len(NAV_NODES)} 个节点全部激活", flush=True)

    from nav2_msgs.action import NavigateToPose
    from nav_msgs.msg import Path as PathMsg
    from rclpy.action import ActionClient

    # 记录规划器实际给出的路径首尾 —— 判断"是不是规划器把机器人送错了方向"
    plan_state = {"n": 0, "first": None, "last": None, "npts": 0}

    def _on_plan(msg):
        if len(msg.poses) >= 2:
            p0 = msg.poses[0].pose.position
            p1 = msg.poses[-1].pose.position
            plan_state["n"] += 1
            plan_state["npts"] = len(msg.poses)
            plan_state["first"] = (float(p0.x), float(p0.y))
            plan_state["last"] = (float(p1.x), float(p1.y))

    node.create_subscription(PathMsg, "/plan", _on_plan, 10)

    if args.controller == "ppo":
        from navigation.ppo_controller import PpoNavigationClient
        ac = PpoNavigationClient(node, bridge,
            os.path.join(PROJECT_ROOT, args.ppo_policy), map_yaml,
            os.path.join(runs_dir, args.tag+"_ppo.jsonl"), lookahead=args.ppo_lookahead, rig=rig, capture=capture)
        resources.callback(ac.close)
        if mission_mode == "detour":
            from navigation.detour import RouteMonitor
            ac.detour = RouteMonitor(map_yaml, capture)
            report["detour"] = ac.detour.data
        control["client"] = ac
        report["ppo"] = ac.stats
        print(f"[ppo] Loaded CPU policy: {ac.stats}", flush=True)
    else:
        ac = ActionClient(node, NavigateToPose, "navigate_to_pose")
    if not ac.wait_for_server(timeout_sec=30.0):
        print("❌ navigate_to_pose 不可用", flush=True)
        return 1

    from navigation.execution import NavigationExecution, TERMINAL
    from std_msgs.msg import String
    from std_srvs.srv import Trigger
    from tf2_ros import Buffer, TransformListener
    from rclpy.time import Time
    tf_buffer = Buffer()
    tf_listener = TransformListener(tf_buffer, node)
    if args.controller == "ppo":
        def local_odometry_tf(message):
            for transform in message.transforms:
                tf_buffer.set_transform(transform, "jetbot_published_wheel_odometry")
        bridge.tf_observer = local_odometry_tf
        resources.callback(setattr, bridge, "tf_observer", None)
        report["localization_tf_source"] = "published_wheel_odometry_local_fanout_and_ros_listener"
    events_file = resources.enter_context(open(
        os.path.join(runs_dir, f"{args.tag}_events.jsonl"), "w", encoding="utf-8"))
    status_pub = node.create_publisher(String, "/navigation/status", 10)
    event_pub = node.create_publisher(String, "/task/events", 10)

    def emit(event):
        msg = String()
        msg.data = json.dumps(event, ensure_ascii=False, allow_nan=False)
        status_pub.publish(msg)
        event_pub.publish(msg)
        events_file.write(msg.data + "\n")
        events_file.flush()

    semantic_task = None
    if semantic_mode:
        from perception.navigation_task import SemanticNavigationTask
        detector_cfg = yaml.safe_load(open(os.path.join(PROJECT_ROOT, "configs/perception/color_baseline.yaml"), encoding="utf-8"))
        if args.controller == "ppo":
            detector_cfg["initial_frame_budget"] = 6
        def emit_semantic(event):
            event["sim_time"] = st["sim_t"]
            msg = String()
            msg.data = json.dumps(event, ensure_ascii=False, allow_nan=False)
            event_pub.publish(msg)
            events_file.write(msg.data + "\n")
            events_file.flush()
        base_detector_cfg = detector_cfg
        initial_pitch = rig.cfg_camera["camera"]["mount"].get("pitch_deg", 0.0)

        def create_semantic_task(index):
            output = os.path.join(runs_dir, args.tag + "_semantic")
            if index > 1:
                output = os.path.join(output, f"step_{index:02d}")
            task = SemanticNavigationTask(args.semantic_color.lower() if args.semantic_color else "pending",
                                          deepcopy(base_detector_cfg), map_yaml, output, emit_semantic)
            if args.instruction:
                detector = f"{args.vlm_backend}_grounding" if cloud else "qwen3_vl_grounding"
                task.data.update(instruction=args.instruction, detector=detector, vlm_calls=[],
                                 vlm_backend=args.vlm_backend, vlm_model=args.vlm_model)
            report["semantic_task"] = task.data
            return task

        semantic_task = create_semantic_task(1)
        if args.instruction:
            from concurrent.futures import ThreadPoolExecutor
            vlm_pool = ThreadPoolExecutor(max_workers=1)
            resources.callback(vlm_pool.shutdown, wait=False, cancel_futures=True)

    def record_step(d_goal=None, samples=0):
        if rec["ff"] is None or (capture and not samples):
            return
        # 跟随相机：用机器人世界位姿 + 平滑后的朝向
        rpos, rq = bot.art.get_world_pose()
        rq = np.asarray(rq, dtype=np.float64)          # (w,x,y,z)
        ryaw = math.atan2(2.0 * (rq[0] * rq[3] + rq[1] * rq[2]),
                          1.0 - 2.0 * (rq[2] ** 2 + rq[3] ** 2))
        if rec["yaw"] is None:
            rec["yaw"] = ryaw
        else:
            # 一阶低通：抑制里程计/物理抖动，否则画面会晃
            dy = math.atan2(math.sin(ryaw - rec["yaw"]),
                            math.cos(ryaw - rec["yaw"]))
            rec["yaw"] += 0.25 * dy
        hx, hy = math.cos(rec["yaw"]), math.sin(rec["yaw"])
        rp = np.asarray(rpos, dtype=np.float64)
        # 机位：机器人后方 1.6 m、高 1.0 m。机器人本体只有约 0.15 m，
        # 3.2 m 外只剩 ~20 px，画面里根本认不出；1.6 m 约 50 px。
        move_camera(rec["cam3"],
                    rp + np.array([-1.6 * hx, -1.6 * hy, 1.00]),
                    rp + np.array([1.2 * hx, 1.2 * hy, 0.32]))
        rec["robot_px"] = (rp, rec["yaw"])
        if capture:
            for _ in range(samples):
                write_frame(d_goal)
            return
        # 按**仿真时间**定帧间隔，而不是按墙钟：渲染速度会波动，
        # 固定墙钟间隔会让视频忽快忽慢。这里把同一帧重复 k 次凑够
        # 该步实际经过的仿真时长，成品即"1 秒视频 = 1 秒仿真"。
        dtf = st["sim_t"] - rec["last_t"]
        rec["last_t"] = st["sim_t"]
        # 小数累加：round() 每步向下取整会累积丢时间，视频越跑越快
        rec["acc"] += dtf * rec["fps"]
        k = int(rec["acc"])
        rec["acc"] -= k
        k = max(0, min(k, 30))
        try:
            for _ in range(k):
                write_frame(d_goal)
        except (BrokenPipeError, ValueError):
            rec["ff"] = None


    def check_canceled():
        if interrupted["value"]:
            bridge.set_motion_enabled(False)
            report["reason"] = "TASK_CANCELED"
            if semantic_task and semantic_task.data["state"] not in ("SUCCEEDED", "FAILED"):
                semantic_task._state("FAILED", "TASK_CANCELED")
            raise RuntimeError("TASK_CANCELED")

    def vlm_call(payload, stage):
        check_canceled()
        if bridge.motion_enabled:
            raise RuntimeError("禁止在运动期间调用大脑")
        def counters():
            return {"sim_time": st["sim_t"], "frames": st["frames"], "scan": bridge.counters["scan"]}
        before = counters()
        if capture:
            capture.api_start(stage, payload, before, len(semantic_task.data["vlm_calls"]))
        start = time.monotonic()
        future = None
        try:
            future = vlm_pool.submit(backend.infer, payload, args.vlm_timeout)
            while not future.done():
                pump(0.05)
                if args.active_search:
                    record_step(None if gx is None else math.hypot(gx-odom.x, gy-odom.y))
                if interrupted["value"]:
                    raise RuntimeError("TASK_CANCELED")
                if time.monotonic() - start > args.vlm_timeout + 1:
                    raise TimeoutError("VLM_TIMEOUT")
            answer = future.result()
        except Exception as exc:
            if future is not None:
                future.cancel()
            reason = "TASK_CANCELED" if interrupted["value"] else "VLM_REQUEST_FAILED"
            if capture:
                capture.api_end(counters(), time.monotonic() - start, reason=reason)
            semantic_task._state("FAILED", reason)
            report["reason"] = reason
            raise RuntimeError(f"{reason}: {exc}") from exc
        after, elapsed = counters(), time.monotonic() - start
        if capture:
            capture.api_end(after, elapsed, answer)
        semantic_task.data["vlm_calls"].append({"stage": stage, "request": payload, "response": answer,
            "wall_seconds": elapsed, "before": before, "after": after})
        return answer

    def reject_vlm(reason, exc):
        semantic_task._state("FAILED", reason)
        report["reason"] = reason
        raise RuntimeError(f"{reason}: {exc}")


    def collect_semantic_frames(phase):
        from perception.rgbd import optical_to_map
        if capture:
            capture.enter(phase, st["sim_t"])
        bridge.set_motion_enabled(False)
        pump(0.5)
        seen = set()
        frame_budget = detector_cfg.get("verification_frame_budget", 3) if phase == "verification" else detector_cfg.get("initial_frame_budget",3)
        deadline = time.monotonic() + (frame_budget * args.vlm_timeout + 5 if args.instruction else 15.0)
        while len(seen) < frame_budget and time.monotonic() < deadline:
            pump(0.15)
            if args.active_search:
                record_step(None if gx is None else math.hypot(gx-odom.x, gy-odom.y))
            frame = rig.camera.get_current_frame(clone=True)
            rgba, depth = frame.get("rgba"), frame.get("distance_to_image_plane")
            frame_id = frame.get("rendering_frame", 0)
            if (frame_id in seen or not frame_id or rgba is None or depth is None
                    or not rgba.size or not depth.size):
                continue
            transform = optical_to_map(odom.pose, rig.cfg_camera["camera"]["mount"], sc["floor_z"])
            pose_at_capture = tuple(odom.pose)
            time_at_capture = st["sim_t"]
            external = instance_boxes = None
            if args.instruction:
                from PIL import Image
                from perception.grounding import localize_bbox
                image_path = semantic_task.output / f"vlm_{phase}_{frame_id}.png"
                Image.fromarray(rgba[:, :, :3]).save(image_path)
                np.savez_compressed(image_path.with_suffix(".npz"), rgb=rgba[:, :, :3], depth=depth,
                                    intrinsics=rig.get_intrinsics(), map_from_optical=transform, robot_pose=pose_at_capture)
                try:
                    if semantic_task.data.get("instance_mode"):
                        instance_boxes = agent.ground_instances(
                            image_path, rgba.shape[1], rgba.shape[0], phase=phase,
                            include_forklifts=(phase == "initial" and
                                semantic_task.data["task_spec"].get("relation") == "beside_forklift"))
                    else:
                        grounded = agent.ground(semantic_task.data["task_spec"]["target_description"],
                                                image_path, rgba.shape[1], rgba.shape[0], phase=phase)
                        if grounded.get("ambiguous"):
                            reject_vlm("TARGET_AMBIGUOUS", "存在多个匹配目标")
                        external = []
                        if grounded["found"]:
                            point = localize_bbox(grounded["bbox_xyxy_pixels"], depth, rig.get_intrinsics(), transform,
                                                  max_depth=detector_cfg["max_depth_m"],
                                                  foreground_mode=semantic_task.target_category == "dolly")
                            low, high = detector_cfg.get("target_height_range_m", detector_cfg["marker_height_range_m"])
                            if not low <= point["position"][2] <= high:
                                raise ValueError("估计点不符合目标高度范围")
                            x1, y1, x2, y2 = grounded["bbox_xyxy_pixels"]
                            point.update(category=semantic_task.target_category, attributes={"color": semantic_task.color},
                                         bbox_xywh=[int(x1), int(y1), int(x2 - x1), int(y2 - y1)],
                                         vlm_grounding=grounded)
                            external.append(point)
                except ValueError as exc:
                    reject_vlm("INVALID_VLM_GROUNDING", exc)
                yaw_drift = math.atan2(math.sin(odom.yaw - pose_at_capture[2]), math.cos(odom.yaw - pose_at_capture[2]))
                if math.hypot(odom.x - pose_at_capture[0], odom.y - pose_at_capture[1]) > 0.01 or abs(yaw_drift) > 0.03:
                    reject_vlm("ROBOT_MOVED_DURING_OBSERVATION", "停车观察期间位移过大")
            semantic_task.observe(rgba[:, :, :3], depth, rig.get_intrinsics(), transform,
                                  pose_at_capture, frame_id, time_at_capture, phase,
                                  frame.get("rendering_time"), detections_override=external,
                                  instance_boxes=instance_boxes)
            if capture:
                if instance_boxes is not None:
                    capture.event("instance_match", st["sim_t"], call_id=capture.counts["api"] - 1,
                                  evidence=semantic_task.data["instance_observations"][-1])
                capture.event("observation", st["sim_t"], camera_frame=int(frame_id),
                              sampled_at=time_at_capture, call_id=capture.counts["api"] - 1,
                              matches=len(semantic_task.data[phase][-1]["matches"]))
            seen.add(frame_id)
            if len(seen) >= 3 and phase == "verification" and semantic_task.verification_ready():
                break
            if len(seen) >= 3 and phase == "initial" and semantic_task.initial_ready():
                break
        if len(seen) < 3:
            raise RuntimeError("RGBD_FRESH_FRAME_TIMEOUT")

    def make_goal(x, y, yaw, frame):
        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = frame
        goal.pose.header.stamp = node.get_clock().now().to_msg()
        goal.pose.pose.position.x = float(x)
        goal.pose.pose.position.y = float(y)
        goal.pose.pose.orientation.z = math.sin(yaw / 2)
        goal.pose.pose.orientation.w = math.cos(yaw / 2)
        return goal

    def make_execution():
        current = NavigationExecution(ac, make_goal, emit=emit,
            stop=lambda: bridge.set_motion_enabled(False),
            no_progress_s=args.no_progress_timeout, backend="ppo" if args.controller == "ppo" else "nav2")
        test_fault.execution = current
        report["execution"] = current
        return current

    execution = make_execution()

    def cancel_navigation(request, response):
        response.success = execution.cancel()
        if semantic_task and semantic_task.data["state"] not in ("SUCCEEDED", "FAILED"):
            interrupted["value"] = True
            bridge.set_motion_enabled(False)
            response.success = True
        response.message = json.dumps(execution.snapshot(), ensure_ascii=False)
        return response

    def get_navigation_status(request, response):
        response.success = True
        snapshot = execution.snapshot()
        if semantic_task:
            snapshot["semantic_task"] = semantic_task.data
            if "brain" in report:
                snapshot["brain"] = report["brain"]
        response.message = json.dumps(snapshot, ensure_ascii=False)
        return response

    node.create_service(Trigger, "/navigation/cancel", cancel_navigation)
    node.create_service(Trigger, "/navigation/get_status", get_navigation_status)
    interrupted = {"value": False}
    def request_cancel(signum, frame):
        interrupted["value"] = True
    for sig in (signal.SIGINT, signal.SIGTERM):
        previous = signal.signal(sig, request_cancel)
        resources.callback(signal.signal, sig, previous)

    gx, gy = args.goal if args.goal is not None else (None, None)
    resources.callback(bridge.set_motion_enabled, False)
    report["stage"] = "EXECUTION"
    localization_check = {"valid": None, "detail": None}
    def localization_valid():
        try:
            transform = tf_buffer.lookup_transform(
                goal_frame, "base_link", Time())
            stamp = transform.header.stamp
            age = st["sim_t"] - (stamp.sec + stamp.nanosec * 1e-9)
            t = transform.transform
            valid = (0 <= age <= 2.0 and all(math.isfinite(v) for v in
                    (t.translation.x, t.translation.y, t.rotation.z, t.rotation.w)))
            detail = f"TF age={age:.3f}s"
        except Exception as exc:
            valid, detail = False, str(exc)
        if not valid and localization_check["valid"] is not False:
            print(f"[nav] 定位检查失败：{detail}", flush=True)
        localization_check.update(valid=valid, detail=detail)
        execution.state["localization_check"] = dict(localization_check)
        return valid

    def execute_search_leg(goal, memory, deadline):
        nonlocal gx, gy
        gx, gy, yaw = goal
        check_canceled()
        if not localization_valid():
            report["reason"] = "LOCALIZATION_LOST"
            raise RuntimeError("LOCALIZATION_LOST")
        bridge.set_motion_enabled(True)
        if capture:
            capture.enter("search_move", st["sim_t"], goal=[gx, gy, yaw])
        execution.submit(gx, gy, goal_frame, st["sim_t"], odom.pose,
                         timeout_s=min(90.0, max(1.0, deadline-st["sim_t"])), yaw=yaw)
        while execution.snapshot()["state"] not in TERMINAL:
            pump(.15)
            record_step(math.hypot(gx-odom.x, gy-odom.y))
            if interrupted["value"]:
                execution.cancel("PROCESS_SIGNAL")
            execution.update(st["sim_t"], odom.pose, localization_valid())
        bridge.set_motion_enabled(False)
        if capture:
            capture.enter("search_stop", st["sim_t"])
        pump(.6)
        memory.record_leg(goal, execution.snapshot(), execution.trajectory, execution.events)
        check_canceled()
        state = execution.snapshot()["state"]
        if state != "SUCCEEDED":
            report["reason"] = "SEARCH_NAVIGATION_" + state
            raise RuntimeError("SEARCH_NAVIGATION_" + state)

    # 先等 DDS 发现和仿真时钟初始化完成，避免首次时钟跳变清空 TF 缓存后
    # 把订阅启动竞态误判为执行中的定位丢失。连续有效后才允许机器人运动。
    bridge.set_motion_enabled(False)
    ready_since = None
    preflight_started = time.monotonic()
    ready_deadline = time.monotonic() + 30.0
    while time.monotonic() < ready_deadline:
        pump(0.1)
        if localization_valid():
            if ready_since is None:
                ready_since = st["sim_t"]
            if st["sim_t"] - ready_since >= 0.5:
                break
        else:
            ready_since = None
    else:
        report["error"] = "TF_PREFLIGHT_TIMEOUT: " + str(localization_check)
        report["startup_diagnostics"] = {"sim_time":st["sim_t"],"frames":st["frames"],
            "sensor_counters":dict(bridge.counters),"tf_frames":tf_buffer.all_frames_as_yaml()}
        print(f"[nav] TF startup diagnostics: {report['startup_diagnostics']}",flush=True)
        return 1
    report["preflight"] = {"wall_seconds":time.monotonic()-preflight_started,
        "sim_time":st["sim_t"],"frames":st["frames"],"localization":dict(localization_check)}
    if interrupted["value"]:
        report["error"] = "导航提交前收到退出信号"
        return 1
    mission = None
    steps = [None]  # 原坐标导航、颜色感知基线仍只执行一次
    if args.instruction:
        report["stage"] = "PLANNING"
        report["brain"]["state"] = "PLANNING"
        agent = NavigationAgent(vlm_call)
        if capture:
            capture.enter("instruction", st["sim_t"])
        if args.active_search:
            rec["last_t"] = st["sim_t"]
        try:
            steps = agent.plan(args.instruction, active_search=args.active_search, multi_step=args.multi_step)
        except UnsupportedInstruction as exc:
            semantic_task.data["task_spec"] = exc.spec
            semantic_task._state("FAILED", "UNSUPPORTED_INSTRUCTION")
            report["reason"] = "UNSUPPORTED_INSTRUCTION"
            return 1
        except ValueError as exc:
            reject_vlm("INVALID_VLM_TASK", exc)
        mission = Mission(steps, report["brain"])
        print(f"[brain] {args.vlm_backend} / {args.vlm_model}，共 {len(steps)} 步", flush=True)

    if args.detour_probe:
        origin = list(odom.pose)
        steps = [args.goal, origin[:2]]
        report["detour"]["probe"] = dict(origin=origin, destination=args.goal, stops=[])

    traj, obs_traj = [], []
    min_obs_gap = 1e9
    for index, spec in enumerate(steps, 1):
        control["step"] = index+1 if args.detour_probe else index
        goal_yaw = 0.0
        if args.detour_probe:
            gx, gy = spec
            goal_yaw = math.atan2(origin[1]-args.goal[1], origin[0]-args.goal[0])
            if index > 1:
                execution = make_execution()
        if capture:
            capture.enter("begin_step", st["sim_t"], step=index)
        if semantic_task:
            report["stage"] = "SEMANTIC_OBSERVE"
            if index > 1:
                # 原地继续任务，保留地图、里程计、ROS 与控制器，清空上一目标的视觉证据。
                gx = gy = None
                report["goal"] = None
                execution = make_execution()
                semantic_task = create_semantic_task(index)
                if rig.cfg_camera["camera"]["mount"].get("pitch_deg", 0.0) != initial_pitch:
                    rig.set_camera_pitch(initial_pitch)
                    pump(0.6)
            if interrupted["value"] or not localization_valid():
                report["reason"] = "TASK_CANCELED" if interrupted["value"] else "LOCALIZATION_LOST"
                return 1
            if bridge.counters["scan"] == 0:
                report["reason"] = "LIDAR_UNAVAILABLE"
                return 1
            semantic_task.data["sensor_counters_before"] = dict(bridge.counters)
            detector_cfg = semantic_task.config
            if mission:
                mission.begin(semantic_task)
                reference = semantic_task.data.get("instance_reference")
                if capture and reference:
                    capture.event("instance_read", st["sim_t"], evidence=reference)
                print(f"[brain] 步骤 {index}/{len(steps)} {spec}", flush=True)
            if args.active_search:
                from navigation.search import SearchMemory, MapObservationPlanner
                search_cfg = scfg.get("active_search")
                if not search_cfg:
                    raise RuntimeError("ACTIVE_SEARCH_CONFIG_MISSING")
                memory = SearchMemory()
                semantic_task.data["search"] = memory.data
                memory.data["policy"] = dict(search_cfg)
                planner = MapObservationPlanner(map_yaml, search_cfg.get("observation_clearance_m", .4),
                    search_cfg["region"], odom.yaw, search_cfg.get("travel_radius_m", 3.2),
                    search_cfg.get("sample_step_m", .8))
                deadline = st["sim_t"] + search_cfg.get("max_sim_seconds", 180.0)
                for observation_index in range(search_cfg.get("max_observations", 6)):
                    if st["sim_t"] >= deadline or interrupted["value"]:
                        break
                    memory.data["state"] = "OBSERVE"
                    semantic_task._state("SEARCH_OBSERVE", "CHECKING_NEW_VIEW")
                    collect_semantic_frames("initial")
                    recent = semantic_task.data["initial"][-3:]
                    found = (semantic_task.initial_ready() if semantic_task.data.get("instance_mode")
                             else len(recent) == 3 and all(len(f["matches"]) == 1 for f in recent))
                    evidence = memory.observe(odom.pose, recent, found, st["sim_t"])
                    planner.mark_observed(odom.pose)
                    evidence["coverage_cells"] = len(planner.seen)
                    print("[search]", json.dumps(evidence, ensure_ascii=False), flush=True)
                    if st["sim_t"] >= deadline:
                        memory.data["budget_exhausted"] = True
                        break
                    if found:
                        memory.data["state"] = "TARGET_DISCOVERED"
                        break
                    if observation_index+1 >= search_cfg.get("max_observations",6):
                        break
                    reference = semantic_task.data.get("instance_reference")
                    choices = []
                    if reference:
                        from navigation.revisit_search import revisit_viewpoints
                        choices = revisit_viewpoints(
                            map_yaml, odom.pose, reference["position"][:2], reference["observed_poses"],
                            memory.data["visited_positions"], clearance=search_cfg.get("observation_clearance_m", .4))
                    candidate = choices[0] if choices else planner.next_goal(odom.pose, memory.data["visited_positions"])
                    if reference:
                        evidence["revisit_viewpoint"] = candidate
                        if capture:
                            capture.event("revisit_viewpoint", st["sim_t"], candidate=candidate,
                                          source_step=reference["source_step"], used_memory=bool(choices))
                    if candidate is None:
                        break
                    memory.data["next_goal"] = candidate
                    memory.data["state"] = "MOVE_TO_OBSERVATION"
                    semantic_task._state("SEARCH_MOVE", "UNVISITED_MAP_VIEW_SELECTED")
                    execute_search_leg(candidate["pose"], memory, deadline)
                    if args.multi_step:
                        traj.extend((x, y) for _, x, y, _ in execution.trajectory)
                check_canceled()
                if not memory.data["target_discovered"] or memory.data.get("budget_exhausted"):
                    memory.data["state"] = "EXHAUSTED"
                    semantic_task._state("FAILED", "SEARCH_BUDGET_EXHAUSTED")
                    report["reason"] = "SEARCH_BUDGET_EXHAUSTED"
                    return 1
            else:
                collect_semantic_frames("initial")
            approach = semantic_task.select()
            if approach is None:
                report["reason"] = semantic_task.data["reason"]
                print(f"[semantic] 拒绝提交导航：{semantic_task.data['reason']}", flush=True)
                return 1
            gx, gy = approach["position"]
            goal_yaw = approach["yaw"]
            report["goal"] = [gx, gy, goal_yaw]
            print(f"[semantic] 视觉目标 {semantic_task.color or semantic_task.target_category} → 接近位姿 ({gx:.3f},{gy:.3f},{goal_yaw:.3f})", flush=True)
        if interrupted["value"] or not localization_valid():
            report["reason"] = "TASK_CANCELED" if interrupted["value"] else "LOCALIZATION_LOST"
            return 1
        if args.instruction and rec["ff"] is not None:
            rp, _ = bot.art.get_world_pose()
            rec["robot_px"] = (np.asarray(rp), bot.pose()[2])
            rec["last_t"] = st["sim_t"]
            for _ in range(args.fps * 2):
                write_frame(math.hypot(gx - odom.x, gy - odom.y), "start_hold")
        check_canceled()
        bridge.set_motion_enabled(True)
        if crossing is not None and not mission_mode:
            crossing.trigger(index, st["sim_t"])
        if capture:
            capture.enter("drive", st["sim_t"], goal=[gx, gy, goal_yaw])
        navigation_task_id = execution.submit(gx, gy, goal_frame, st["sim_t"], odom.pose,
                                              timeout_s=args.timeout, yaw=goal_yaw)
        if semantic_task:
            semantic_task.data["navigation_task_id"] = navigation_task_id

        # ---- 主循环 ----
        last_print = -99.0
        while execution.snapshot()["state"] not in TERMINAL:
            pump(0.25)
            ox, oy, oyaw = odom.pose
            traj.append((ox, oy))
            # 用机器人**当前**世界位姿算与障碍物的距离（不是出生点）
            rw, _ = bot.art.get_world_pose()
            for o in obstacles:
                wx, wy, _ = o["ob"].last_pose
                # 世界 → odom：
                #   地图模式：里程计 reset 到世界位姿，odom ≈ 世界，直接照抄
                #   无图模式：odom 原点在出生点、+x 是初始朝向(世界+y)，
                #             故 odom = (wy-spy, -(wx-spx))
                if use_map:
                    obs_traj.append((wx, wy))
                else:
                    obs_traj.append((wy - spawn_w[1], -(wx - spawn_w[0])))
                d = math.hypot(wx - float(rw[0]), wy - float(rw[1]))
                min_obs_gap = min(min_obs_gap, d)

            d_goal = math.hypot(gx - ox, gy - oy)
            record_step(d_goal)
            if st["sim_t"] - last_print > 5.0:
                last_print = st["sim_t"]
                print(f"[nav]   t={st['sim_t']:6.1f}s odom ({ox:+.2f},{oy:+.2f},"
                      f"{math.degrees(oyaw):+6.1f}°) 距目标 {d_goal:.2f} m "
                      f"cmd=({bridge.last_cmd[0]:+.2f},{bridge.last_cmd[1]:+.2f})",
                      flush=True)
            if interrupted["value"]:
                execution.cancel("PROCESS_SIGNAL")
            if (args.cancel_after is not None and st["sim_t"] -
                    execution.snapshot()["started_sim_time"] >= args.cancel_after):
                execution.cancel("CANCEL_AFTER")
            execution.update(st["sim_t"], odom.pose, localization_valid())

        bridge.set_motion_enabled(False)
        if capture:
            capture.enter("stop_check", st["sim_t"])
        pump(1.0)
        # 停稳后再观察一段仿真时间，用真值评测停车，不向控制器提供真值。
        stop_pose = bot.pose()
        stop_started = st["sim_t"]
        while st["sim_t"] - stop_started < 1.0:
            pump(0.05)
        stopped_pose = bot.pose()
        stop_dyaw = math.atan2(math.sin(stopped_pose[2] - stop_pose[2]),
                              math.cos(stopped_pose[2] - stop_pose[2]))
        stop_check = {"observation_s": st["sim_t"] - stop_started,
                      "translation_m": math.hypot(stopped_pose[0] - stop_pose[0],
                                                   stopped_pose[1] - stop_pose[1]),
                      "yaw_change_rad": abs(stop_dyaw),
                      "motion_enabled": bridge.motion_enabled,
                      "last_cmd": list(bridge.last_cmd)}
        stop_check["passed"] = (stop_check["translation_m"] <= 0.01
                                 and stop_check["yaw_change_rad"] <= 0.05
                                 and not bridge.motion_enabled
                                 and bridge.last_cmd == (0.0, 0.0))
        if capture:
            capture.event("stop_check", st["sim_t"], **stop_check)
        print(f"[nav] 停车检查：{stop_check}", flush=True)
        semantic_ok = True
        if semantic_task:
            report["stage"] = "SEMANTIC_VERIFY"
            if execution.snapshot()["state"] == "SUCCEEDED" and stop_check["passed"]:
                if semantic_task.target_category in {"forklift", "dolly", "pallet", "bin"}:
                    target = semantic_task.data["selected"]["position"]
                    mount = rig.cfg_camera["camera"]["mount"]
                    distance = math.hypot(target[0] - odom.x, target[1] - odom.y)
                    pitch = min(30.0, max(-20.0, math.degrees(math.atan2(target[2] - mount["translate"][2], distance))))
                    rig.set_camera_pitch(pitch)
                    semantic_task.data["verification_camera_pitch_deg"] = pitch
                    pump(0.6)
                semantic_task.begin_verification()
                collect_semantic_frames("verification")
            semantic_task.data["sensor_counters_after"] = dict(bridge.counters)
            semantic_ok = semantic_task.finish(execution.snapshot()["state"], stop_check)
            if "search" in semantic_task.data:
                semantic_task.data["search"]["state"] = "COMPLETED" if semantic_ok else "APPROACH_FAILED"
            print(f"[semantic] 任务 {semantic_task.data['state']} / {semantic_task.data['reason']}", flush=True)
        summary = execution.snapshot()
        nav_status = summary["nav2_status"]

        if args.detour_probe:
            report["detour"]["probe"]["stops"].append(dict(execution=summary, stop=stop_check,
                                                           actual=list(stopped_pose)))
            if summary["state"] != "SUCCEEDED" or not stop_check["passed"]:
                semantic_ok = False
                break
        if mission:
            if interrupted["value"]:
                report["reason"] = "TASK_CANCELED"
                return 1
            semantic_ok = mission.finish(semantic_task, summary, stop_check, execution.trajectory)
            if not semantic_ok:
                break
            if capture and index in mission.sources:
                capture.event("instance_write", st["sim_t"], evidence=mission.data["instance_memory"][str(index)])
            if capture and "same_instance_as_step" in spec:
                capture.event("instance_confirmed", st["sim_t"],
                              **mission.data["steps"][index-1]["reidentified"])

    if capture:
        capture.enter("summary", st["sim_t"])
    if args.instruction and rec["ff"] is not None:
        for _ in range(args.fps * 2):
            write_frame(math.hypot(gx - odom.x, gy - odom.y), "end_hold")
    if rec["ff"] is not None:
        try:
            rec["ff"].stdin.close()
        except Exception:
            pass
        close_video(rec["ff"])
        if capture and rec["ff"].returncode:
            raise RuntimeError("VIDEO_ENCODING_FAILED")
        outp = os.path.join(PROJECT_ROOT, args.record)
        if os.path.isfile(outp):
            print(f"[nav] 视频 {args.record} "
                  f"({rec['n']} 帧, {os.path.getsize(outp)/1e6:.1f} MB)",
                  flush=True)
        rec["ff"] = None

    ox, oy, oyaw = odom.pose
    final_err = math.hypot(gx - ox, gy - oy)
    status_name = summary["state"]
    ok = status_name == "SUCCEEDED" and semantic_ok and (stop_check["passed"] if semantic_task else True)
    if crossing is not None:
        crossing.data["passed"] = crossing.passed()
        if ok and not crossing.data["passed"]:
            report["reason"] = "CROSSING_FAILED"
        ok = ok and crossing.data["passed"]
        print('[crossing] Result', {k:v for k,v in crossing.data.items() if k!='samples'}, flush=True)
    print(f"\n[nav] ==== 结果 ====", flush=True)
    print(f"[nav] 状态 {status_name}   目标 ({gx:+.2f},{gy:+.2f})  "
          f"终点 ({ox:+.2f},{oy:+.2f})  误差 {final_err:.3f} m", flush=True)
    print(f"[nav] 仿真 {st['sim_t']:.1f} s，帧 {st['frames']}", flush=True)
    if obstacles:
        print(f"[nav] 与障碍物中心的最近距离 {min_obs_gap:.3f} m", flush=True)
    if plan_state["n"]:
        print(f"[nav] 规划路径 {plan_state['n']} 条（最后一条 {plan_state['npts']} 点）："
              f"起点 {np.round(plan_state['first'],2)} → 终点 "
              f"{np.round(plan_state['last'],2)}", flush=True)
    else:
        print("[nav] ⚠️ 从未收到 /plan（规划器一次都没成功）", flush=True)
    if crossing is not None and status_name == "SUCCEEDED" and not crossing.passed():
        print("[nav] 导航已到达，横穿避障验收失败", flush=True)
    else:
        print(f"[nav] {'✅ 到达目标' if ok else '❌ 未到达'}", flush=True)

    rec = {"scene": sc["id"], "headless": args.headless, "render_config": render_config, "scene_config_path": scene_config, "brain": report.get("brain"),
           "controller": args.controller, "ppo": report.get("ppo"),"preflight":report.get("preflight"),
           "localization_tf_source":report.get("localization_tf_source","ros_listener"),
           "evaluation_pose": {"ground_truth":list(stopped_pose),"odometry":list(odom.pose),
               "position_drift_m":math.hypot(stopped_pose[0]-odom.x,stopped_pose[1]-odom.y),
               "yaw_drift_rad":abs(math.atan2(math.sin(stopped_pose[2]-odom.yaw),math.cos(stopped_pose[2]-odom.yaw)))},
           "scene_config_snapshot": report["scene_config_snapshot"], "goal_odom": [gx, gy],
           "final_odom": [ox, oy, math.degrees(oyaw)],
           "final_err_m": final_err, "ok": bool(ok),
           "status": nav_status, "status_name": status_name,
           "execution": summary, "events": execution.events,
           "semantic_task": semantic_task.data if semantic_task else None,
           "task_status": mission.data["state"] if mission else (semantic_task.data["state"] if semantic_task else status_name),
           "sensor_counters": dict(bridge.counters),
           "trajectory_samples": execution.trajectory,
           "goal_frame": goal_frame,
           "test_fault": test_fault.evidence, "stop_check": stop_check,
           "sim_seconds": st["sim_t"], "frames": st["frames"],
           "obstacles_enabled": bool(obstacles), "forklift_crossing": report.get("forklift_crossing"),
           "min_obstacle_dist_m": (min_obs_gap if obstacles else None),
           "traj": traj, "obstacle_traj": obs_traj,
           "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
    if not ok:
        rec["reason"] = report.get("reason") or (mission.data.get("reason") if mission else None) or "TASK_FAILED"
    if "detour" in report:
        rec["detour"] = report["detour"]
    if capture:
        capture.close(ok, rec.get("reason"), report=rec)
    else:
        with open(report["path"], "w", encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False, indent=1)
    report["finished"] = True

    # ---- 出图 ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager

        CJK = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
        if os.path.isfile(CJK):
            font_manager.fontManager.addfont(CJK)
            _cjk_name = font_manager.FontProperties(fname=CJK).get_name()
            plt.rcParams["font.family"] = _cjk_name
        plt.rcParams.update({"figure.facecolor": "#fcfcfb",
                             "axes.facecolor": "#fcfcfb",
                             "savefig.facecolor": "#fcfcfb",
                             "axes.edgecolor": "#c3c2b7",
                             "xtick.color": "#898781",
                             "ytick.color": "#898781",
                             "font.size": 10, "figure.dpi": 150,
                             "savefig.dpi": 150})
        fig, ax = plt.subplots(figsize=(6.4, 7.2))
        if obs_traj:
            op = np.array(obs_traj)
            ax.scatter(op[:, 0], op[:, 1], s=2, color="#eb6834", alpha=0.35,
                       label="障碍物经过的位置")
        tr = np.array(traj)
        ax.plot(tr[:, 0], tr[:, 1], color="#2a78d6", lw=2.0, label="机器人轨迹")
        # 起点取轨迹第一个点（无图模式是 (0,0)，地图模式是里程计的初始世界位姿）
        ax.scatter([tr[0, 0]], [tr[0, 1]], s=90, facecolor="none",
                   edgecolor="#2a78d6", linewidth=2, label="起点")
        ax.scatter([gx], [gy], s=200, marker="*", color="#1baf7a",
                   edgecolor="#fcfcfb", linewidth=1.5, label="目标")
        ax.scatter([tr[-1, 0]], [tr[-1, 1]], s=70, marker="s", color="#2a78d6",
                   label="终点")
        ax.set_xlabel("odom x (m)  —— 机器人初始朝向")
        ax.set_ylabel("odom y (m)")
        ax.set_aspect("equal")
        ax.grid(True, color="#e1e0d9", lw=0.7)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(frameon=False, fontsize=9, loc="best")
        ax.set_title(f"仓库导航避障：终点误差 {final_err:.2f} m", pad=10)
        fig.tight_layout()
        png = os.path.join(runs_dir, f"{args.tag}_traj.png")
        fig.savefig(png, bbox_inches="tight")
        plt.close(fig)
        print(f"[nav] 轨迹图 → {png}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[nav] ⚠️ 出图失败: {e}", flush=True)

    return 0 if ok else 1


def stop_process(proc):
    """回收本次创建的整个进程组，包括已退出 launch 的子进程。"""
    for sig, timeout in ((signal.SIGINT, 5), (signal.SIGTERM, 3),
                         (signal.SIGKILL, 2)):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            break
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            continue
        # launch 已退出也继续清理同组残留子进程。
    try:
        proc.wait(timeout=2)
    except subprocess.TimeoutExpired:
        pass


def close_video(proc):
    if proc.stdin and not proc.stdin.closed:
        try:
            proc.stdin.close()
        except BrokenPipeError:
            pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=2)


def write_failure_report(report):
    if "path" not in report or report.get("finished"):
        return
    execution = report.get("execution")
    snapshot = execution.snapshot() if execution else None
    terminal = {"SUCCEEDED", "BLOCKED", "TIMEOUT", "CANCELED", "LOCALIZATION_LOST", "FAILED"}
    nav_state = snapshot["state"] if snapshot and snapshot["state"] in terminal else "FAILED"
    if report.get("brain"):
        Mission.abort(report["brain"], report.get("reason", "RUNNER_ERROR"))
    payload = {"status_name": nav_state, "status": snapshot.get("nav2_status") if snapshot else None,
               "forklift_crossing": report.get("forklift_crossing"),
               "brain": report.get("brain"),
               "task_status": "FAILED", "ok": False,
               "reason": report.get("reason", "RUNNER_ERROR" if "error" in report else "STARTUP_FAILED"),
               "semantic_task": report.get("semantic_task"),
               "stage": report["stage"], "headless": report.get("headless"), "error": report.get("error"),
               "render_config": report.get("render_config"),
               "scene_config_path": report.get("scene_config_path"),
               "scene_config_snapshot": report.get("scene_config_snapshot"),
               "goal": report.get("goal"),
               "execution": snapshot,
               "controller":report.get("controller"),"ppo":report.get("ppo"),
               "startup_diagnostics":report.get("startup_diagnostics"),
               "events": execution.events if execution else [],
               "trajectory_samples": execution.trajectory if execution else []}
    if report.get("detour"):
        payload["detour"] = report["detour"]
    if report.get("recorder"):
        encoder = report.get("encoder")
        if encoder is not None:
            close_video(encoder)
            if encoder.returncode:
                payload["video_error"] = "VIDEO_ENCODING_FAILED"
        report["recorder"].close(False, payload["reason"], report=payload)
    else:
        with open(report["path"], "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)


def main():
    report = {}
    with ExitStack() as resources:
        try:
            return run(resources, report)
        except Exception as exc:
            report["error"] = str(exc)
            raise
        finally:
            # Kit 关闭可能直接终止解释器，必须在 app.close 前落盘。
            write_failure_report(report)



if __name__ == "__main__":
    os.environ.pop("DEEPSEEK_API_KEY", None)
    sys.exit(main())
