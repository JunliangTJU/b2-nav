#!/usr/bin/env python3
"""
场景启动脚本：在 Isaac Sim 中打开项目场景

场景与资产路径全部来自 configs/runtime_manifest.yaml —— 单一数据源，
符合实施文档 §2.2「API 示例与启动脚本以该清单为准」。

【方式一】完整界面（推荐，能看到 Isaac Sim 编辑器）
    scripts/open_gui.sh                 # 默认 room_debug
    scripts/open_gui.sh office_nav
  内部走 isaac-sim.sh --exec，加载 isaacsim.exp.full.kit，含菜单栏与全部面板。

【方式二】仅视口，无编辑器界面（适合脚本化验证）
    scripts/isaac_python.sh sim/launch_scene.py --scene room_debug

⚠️ 关键区别（实测确认）：
   SimulationApp 加载的是 isaacsim.exp.base.python.kit，不含 HydrogenGUI，
   因此没有菜单栏、属性面板和视口窗口 —— 只有一个隐藏的小窗口。
   要看完整界面必须用方式一。
"""

import argparse
import os
import sys

PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
MANIFEST_PATH = os.path.join(PROJECT_ROOT, "configs", "runtime_manifest.yaml")


def log(msg):
    print(f"[launch_scene] {msg}", flush=True)


def load_manifest():
    """读取运行清单。"""
    try:
        import yaml
    except ImportError:
        sys.exit("❌ 缺少 pyyaml。请用 Isaac Sim 自带解释器运行。")
    if not os.path.isfile(MANIFEST_PATH):
        sys.exit(f"❌ 找不到运行清单: {MANIFEST_PATH}")
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def in_kit_app():
    """判断是否已运行在 Isaac Sim 应用内（即由 --exec 启动）。"""
    try:
        import omni.kit.app

        return omni.kit.app.get_app() is not None
    except Exception:  # noqa: BLE001
        return False


# 在模块导入时确定运行模式。--exec 模式下不能调用 sys.exit()：
# kit 会把 SystemExit 当成退出应用的指令（SystemExit → kit_exit），
# 导致场景加载完后整个 Isaac Sim 被关掉。
RUNNING_IN_KIT = in_kit_app()


def parse_args():
    """解析参数。

    注意：--exec 模式下 sys.argv 是 kit 应用自己的参数，
    因此场景编号额外支持从环境变量 PROJECT_SCENE 读取（由 open_gui.sh 注入），
    并用 parse_known_args 容忍无关参数。
    """
    parser = argparse.ArgumentParser(add_help=True)
    parser.add_argument("--scene", default=None, help="场景编号")
    parser.add_argument("--list", action="store_true", help="列出可用场景")
    parser.add_argument("--no-robot", action="store_true", help="不加载 JetBot")
    parser.add_argument("--play", action="store_true", help="加载后自动播放")
    parser.add_argument("--no-camera", action="store_true", help="不调整视角")
    parser.add_argument("--headless", action="store_true", help="仅方式二有效")

    args, _unknown = parser.parse_known_args()

    # 环境变量优先（--exec 传不了参数）
    args.scene = os.environ.get("PROJECT_SCENE") or args.scene or "room_debug"
    if os.environ.get("PROJECT_NO_ROBOT") == "1":
        args.no_robot = True
    if os.environ.get("PROJECT_PLAY") == "1":
        args.play = True
    return args


def load_scene_config(scene_id, config_path=None):
    """读 configs/scenes/<id>.yaml（若存在）。

    场景配置里可以有场景特有的出生点与动态障碍。仓库场景必须有：
    它的原点 (0,0) 在货架里，用默认出生点会把机器人卡死。
    """
    import os
    import yaml

    p = os.path.join(PROJECT_ROOT, config_path or f"configs/scenes/{scene_id}.yaml")
    if not os.path.isfile(p):
        return None
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f)


_DYN_SUB = None          # 保住订阅对象，否则会被 GC 回收、障碍物立刻不动


def attach_dynamic_obstacles(scfg):
    """按场景配置创建动态障碍，并注册每帧更新回调。

    Isaac Sim 的界面模式没有"每帧循环"可以给我们插代码，
    所以用 kit 的 update 事件流挂一个回调，用时间轴当前时间驱动障碍物。
    """
    global _DYN_SUB
    if not scfg or not scfg.get("dynamic_obstacles"):
        return []

    import omni.kit.app
    import omni.timeline

    from sim.dynamic_obstacle import KinematicObstacle

    sc = scfg["scene"]
    obs = []
    for i, oc in enumerate(scfg["dynamic_obstacles"]):
        ob = KinematicObstacle(
            prim_path=f"/World/DynamicObstacles/obs_{i}",
            size=oc["size"], waypoints=oc["waypoints"],
            speed_mps=oc["speed_mps"], floor_z=sc["floor_z"],
            dwell_s=oc.get("dwell_s", 0.0),
            initial_delay_s=oc.get("initial_delay_s", 0.0),
            loop=oc.get("loop", True),
            color=tuple(oc.get("color", (0.9, 0.35, 0.1))),
        )
        obs.append(ob)
        log(f"✅ 动态障碍 [{oc.get('behavior','?')}] → {ob.prim_path}  "
            f"{oc['speed_mps']} m/s")

    tl = omni.timeline.get_timeline_interface()

    def _tick(_e):
        t = tl.get_current_time()
        for ob in obs:
            ob.update(t)

    _DYN_SUB = omni.kit.app.get_app().get_update_event_stream() \
        .create_subscription_to_pop(_tick, name="project_dynamic_obstacles")
    log(f"✅ 已注册动态障碍更新回调（{len(obs)} 个）")
    return obs


def load_scene(asset_root, scene, robot_path, no_robot, play, no_camera, gui,
               scene_id=None):
    """把场景与机器人加载进当前 stage。返回 True 表示成功。"""
    import omni.usd
    from isaacsim.core.utils.stage import add_reference_to_stage

    st = omni.usd.get_context().get_stage()
    scfg = load_scene_config(scene_id, scene.get("config")) if scene_id else None

    scene_usd = asset_root + scene["path"]
    if not os.path.isfile(scene_usd):
        log(f"❌ 场景资产不存在: {scene_usd}")
        return False
    add_reference_to_stage(usd_path=scene_usd, prim_path="/World/Environment")
    log(f"✅ 场景已加载 → /World/Environment  ({scene['path']})")

    if not no_robot:
        robot_usd = asset_root + robot_path
        if os.path.isfile(robot_usd):
            add_reference_to_stage(usd_path=robot_usd, prim_path="/World/Robot")
            # 抬高一点避免与地面初始穿透（§5.2 步骤 4）
            from pxr import UsdGeom

            x = UsdGeom.Xformable(st.GetPrimAtPath("/World/Robot"))
            x.ClearXformOpOrder()
            # 场景配置里给了出生点就用它（仓库原点在货架里，默认值不能用）
            spawn = (0.0, 0.0, 0.05)
            if scfg and scfg.get("scene", {}).get("spawn"):
                spawn = tuple(float(v) for v in scfg["scene"]["spawn"])
                log(f"   出生点取自场景配置: {spawn}")
            x.AddTranslateOp().Set(spawn)
            if scfg and "initial_yaw_deg" in scfg.get("scene", {}):
                import math
                from pxr import Gf
                yaw = math.radians(scfg["scene"]["initial_yaw_deg"])
                x.AddOrientOp().Set(Gf.Quatf(math.cos(yaw / 2), Gf.Vec3f(0, 0, math.sin(yaw / 2))))
            log("✅ JetBot 已加载 → /World/Robot")
        else:
            log(f"⚠️  JetBot 资产不存在，跳过: {robot_usd}")

    if not no_camera:
        try:
            from isaacsim.core.utils.viewports import set_camera_view

            # 俯视机器人，方便确认它是否稳稳落在地面上
            set_camera_view(eye=(scfg or {}).get("scene", {}).get("overview_eye", [2.2, 2.2, 1.6]),
                            target=(scfg or {}).get("scene", {}).get("overview_target", [0.0, 0.0, 0.15]))
            log("✅ 视角已对准机器人")
        except Exception as e:  # noqa: BLE001
            log(f"⚠️  视角设置失败（不影响使用）: {e}")

    if scfg and scfg.get("semantic_targets"):
        from sim.semantic_targets import create_semantic_targets
        targets = create_semantic_targets(st, scfg)
        log(f"✅ 静态语义目标已创建（{len(targets)} 个，带碰撞）")
    if scfg and (scfg.get("warehouse_props") or scfg.get("racks")):
        from sim.warehouse_layout import create_warehouse_layout
        props = create_warehouse_layout(st, scfg, asset_root)
        log(f"✅ 仓库物件已创建（{len(props)} 个，静态碰撞）")
    if scfg and scfg.get("forklift_crossing", {}).get("mode") in ("revisit", "detour"):
        # An editor preview has no navigation goal. Leave the truck at its true start.
        from sim.mission_forklift import MissionForklift
        vehicle = MissionForklift(scfg["forklift_crossing"], asset_root, scfg["scene"]["floor_z"])
        vehicle.close()
        log("演示叉车在初始位置待命，动态测试请使用 scripts/demo/check_scene.py")
    attach_dynamic_obstacles(scfg)

    if play:
        try:
            import omni.timeline

            omni.timeline.get_timeline_interface().play()
            log("▶  已开始播放")
        except Exception as e:  # noqa: BLE001
            log(f"⚠️  自动播放失败: {e}")
    return True


def main():
    args = parse_args()
    manifest = load_manifest()
    asset_root = manifest["simulation"]["asset_root"]
    scenes = manifest["assets"]["scenes"]
    robot_path = manifest["assets"]["robots"]["jetbot"]["path"]

    # ------------------------------------------------------------ --list
    if args.list:
        print(f"资产根: {asset_root}\n")
        print(f"{'场景编号':<18} {'阶段':<18} 资产路径")
        print("-" * 78)
        for sid, s in scenes.items():
            local = os.path.isfile(os.path.join(asset_root, s["path"].lstrip("/")))
            status = "已安装" if local else "未安装"
            print(f"{sid:<18} {s.get('phase', '-'):<18} {s['path']}  [{status}]")
        return 0

    if args.scene not in scenes:
        print(f"❌ 未知场景 '{args.scene}'。可用：{', '.join(scenes)}")
        return 1

    scene = scenes[args.scene]
    gui_mode = RUNNING_IN_KIT

    # ============================================================ 方式一
    if gui_mode:
        log(f"运行于 Isaac Sim 完整界面内（--exec），场景: {args.scene}")
        ok = load_scene(asset_root, scene, robot_path, args.no_robot,
                        args.play, args.no_camera, gui=True,
                        scene_id=args.scene)
        if ok:
            log("场景已就绪。Isaac Sim 界面保持打开，关闭窗口即退出。")
        # 返回后由 Isaac Sim 自身的主循环接管，界面保持可用
        return 0 if ok else 1

    # ============================================================ 方式二
    log(f"独立模式（无编辑器界面），场景: {args.scene}")
    log("提示：要看完整界面请用 scripts/open_gui.sh")
    log("启动中（首启动需编译着色器，约 3 分钟；之后约 10 秒）...")

    from isaacsim.simulation_app import SimulationApp

    simulation_app = SimulationApp({"headless": args.headless})

    try:
        ok = load_scene(asset_root, scene, robot_path, args.no_robot,
                        args.play, args.no_camera, gui=not args.headless,
                        scene_id=args.scene)
    except Exception as e:  # noqa: BLE001
        import traceback

        log(f"❌ 加载失败: {e}")
        traceback.print_exc()
        ok = False

    if ok:
        log("场景已就绪。关掉窗口即退出。")

    while simulation_app.is_running():
        simulation_app.update()

    simulation_app.close()
    return 0 if ok else 1


if __name__ == "__main__":
    _code = main()
    # --exec 模式下只返回退出码，绝不调用 sys.exit() —— 否则会关掉整个 Isaac Sim。
    # 详见文件顶部说明与 configs/runtime_manifest.yaml 的 launch_modes.gotcha2。
    if not RUNNING_IN_KIT:
        sys.exit(_code)
