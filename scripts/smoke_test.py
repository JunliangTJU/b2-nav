#!/usr/bin/env python3
"""
仿真冒烟测试：仿真启动 + 最小场景加载

必须用 Isaac Sim 自带解释器运行（不是系统 python）：
    scripts/isaac_python.sh scripts/smoke_test.py            # 无窗口
    scripts/isaac_python.sh scripts/smoke_test.py --gui      # 显示窗口
    scripts/isaac_python.sh scripts/smoke_test.py --save     # 另存项目主场景

依据：运行验证清单
产出：验证 Isaac Sim 可启动、资产根可达、Simple Room 与 JetBot 可加载，
      并读取 JetBot 实际关节与质量参数（§6.1 要求数值从实际资产读取）。

注意：Isaac Sim 4.5 中 omni.isaac.* 已标记废弃，新命名空间为 isaacsim.*。
      本脚本优先使用新命名空间，并保留旧路径回退。
"""

import argparse
import os
import sys
import traceback

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 文档 §5.1 / §6.1；路径取自 configs/runtime_manifest.yaml（4.5 实测值）
SCENE_ASSET = "/Isaac/Environments/Simple_Room/simple_room.usd"
ROBOT_ASSET = "/Isaac/Robots/Jetbot/jetbot.usd"

SCENE_PRIM = "/World/Environment"
ROBOT_PRIM = "/World/Robot"

# 车轮关节名里通常含这些关键词，用于定位轮径/轮距（§6.2 标定输入）
WHEEL_HINTS = ("wheel", "left", "right")

failures = []
notes = []


def stage(n, total, title):
    print(f"\n[{n}/{total}] {title}", flush=True)


def ok(msg):
    print(f"      ✅ {msg}", flush=True)


def info(msg):
    print(f"         {msg}", flush=True)


def fail(msg):
    print(f"      ❌ {msg}", flush=True)
    failures.append(msg)


def note(msg):
    print(f"      ⚠️  {msg}", flush=True)
    notes.append(msg)


def import_first(module_names, attr=None):
    """按顺序尝试多个模块路径，返回第一个可用的（兼容新旧命名空间）。"""
    import importlib

    last_err = None
    for name in module_names:
        try:
            mod = importlib.import_module(name)
            return getattr(mod, attr) if attr else mod
        except Exception as e:  # noqa: BLE001
            last_err = e
    raise ImportError(f"以下模块均不可用: {module_names} (最后错误: {last_err})")


def main():
    parser = argparse.ArgumentParser(description="仿真冒烟测试")
    parser.add_argument("--gui", action="store_true", help="显示窗口（默认 headless）")
    parser.add_argument("--save", action="store_true", help="保存项目主场景到 assets/scenes/")
    parser.add_argument("--steps", type=int, default=120, help="加载后步进次数（默认 120）")
    args = parser.parse_args()

    TOTAL = 6

    # ---------------------------------------------------------------- 1
    stage(1, TOTAL, "启动 Isaac Sim")
    try:
        SimulationApp = import_first(
            ["isaacsim.simulation_app", "omni.isaac.kit"], "SimulationApp"
        )
        simulation_app = SimulationApp({"headless": not args.gui})
        ok(f"SimulationApp 启动成功（headless={not args.gui}）")
    except Exception as e:  # noqa: BLE001
        fail(f"SimulationApp 启动失败: {e}")
        traceback.print_exc()
        return 1

    # 所有后续工作放在 try 内；汇总必须在 close() 之前打印，
    # 因为 SimulationApp.close() 会直接结束进程，之后的代码不会执行。
    try:
        from pxr import Usd, UsdPhysics

        get_assets_root_path = import_first(
            ["isaacsim.storage.native", "isaacsim.core.utils.nucleus",
             "omni.isaac.core.utils.nucleus"],
            "get_assets_root_path",
        )
        add_reference_to_stage = import_first(
            ["isaacsim.core.utils.stage", "omni.isaac.core.utils.stage"],
            "add_reference_to_stage",
        )

        # ------------------------------------------------------------ 2
        stage(2, TOTAL, "版本与资产根")
        try:
            get_version = import_first(
                ["isaacsim.core.version", "omni.isaac.version"], "get_version"
            )
            v = get_version()
            # get_version() 返回元组 (version, build_type, major, ..., full_version)
            if isinstance(v, (tuple, list)):
                info(f"Isaac Sim : {v[0]}-{v[1] if len(v) > 1 else ''}  [{v[-1]}]")
            else:
                info(f"Isaac Sim : {v}")
        except Exception:  # noqa: BLE001
            # 回退：直接读安装目录的 VERSION 文件
            vfile = os.path.join(os.path.expanduser("~"), "isaacsim", "VERSION")
            if os.path.isfile(vfile):
                info(f"Isaac Sim : {open(vfile).read().strip()}  (来自 VERSION 文件)")
            else:
                note("无法获取 Isaac Sim 版本号")

        asset_root = get_assets_root_path()
        if not asset_root:
            fail("get_assets_root_path() 返回空 —— 资产根未配置")
            asset_root = ""
        else:
            info(f"资产根    : {asset_root}")
            if asset_root.startswith("/"):
                ok("资产根指向本地目录（符合 runtime_manifest 预期）")
            else:
                note("资产根为远程地址，与 manifest 记录的本地路径不一致")

        # ------------------------------------------------------------ 3
        stage(3, TOTAL, "加载 Simple Room 与 JetBot")
        for label, asset, prim in (("Simple Room", SCENE_ASSET, SCENE_PRIM),
                                   ("JetBot", ROBOT_ASSET, ROBOT_PRIM)):
            usd_path = asset_root + asset
            if not os.path.isfile(usd_path):
                fail(f"{label} 资产文件不存在: {usd_path}")
                continue
            try:
                add_reference_to_stage(usd_path=usd_path, prim_path=prim)
                ok(f"{label} 已引用 → {prim}")
            except Exception as e:  # noqa: BLE001
                fail(f"{label} 加载失败: {e}")

        for _ in range(5):
            simulation_app.update()

        import omni.usd

        st = omni.usd.get_context().get_stage()
        for label, prim in (("Simple Room", SCENE_PRIM), ("JetBot", ROBOT_PRIM)):
            p = st.GetPrimAtPath(prim)
            if p and p.IsValid():
                n = len(list(p.GetAllChildren()))
                ok(f"{label} prim 有效（{n} 个直接子节点）")
            else:
                fail(f"{label} prim 无效: {prim}")

        # ------------------------------------------------------------ 4
        stage(4, TOTAL, "JetBot 实际参数（§6.1：从资产读取，勿抄示例值）")
        robot = st.GetPrimAtPath(ROBOT_PRIM)
        if not (robot and robot.IsValid()):
            fail("JetBot prim 无效，跳过参数读取")
        else:
            # 用字符串类型名判断，避免 HasAPI/IsA 混用（typed schema 不能传给 HasAPI）
            JOINT_TYPES = {
                "PhysicsRevoluteJoint", "PhysicsPrismaticJoint",
                "PhysicsFixedJoint", "PhysicsSphericalJoint",
            }
            joints, bodies, mass = [], [], 0.0
            for p in Usd.PrimRange(robot):
                tname = str(p.GetTypeName())
                if tname in JOINT_TYPES:
                    joints.append((p.GetName(), tname))
                if p.HasAPI(UsdPhysics.RigidBodyAPI):
                    bodies.append(p.GetName())
                if p.HasAPI(UsdPhysics.MassAPI):
                    m = UsdPhysics.MassAPI(p).GetMassAttr().Get()
                    if m:
                        mass += float(m)

            info(f"关节 ({len(joints)}):")
            for name, tname in joints[:12]:
                info(f"    - {name}  [{tname}]")

            wheel_joints = [n for n, _ in joints if any(h in n.lower() for h in WHEEL_HINTS)]
            info(f"疑似车轮关节: {wheel_joints if wheel_joints else '(未按名称匹配到)'}")
            info(f"刚体 ({len(bodies)}): {', '.join(bodies[:8])}")
            info(f"质量合计  : {mass:.4f} kg")

            if joints:
                ok(f"关节读取成功（{len(joints)} 个）")
            else:
                fail("未读到任何关节 —— 差速控制无法标定")

            # §6.2 需要轮距 b 与轮半径 r 才能做差速标定；此处只确认关节存在，
            # 精确数值（轴位置、几何半径）留待 P1 用 Articulation API 单独标定。
            if len(wheel_joints) >= 2:
                info("→ 轮距轮半径标定：P1 阶段用 Articulation API 单独测（§6.2）")
            else:
                note("车轮关节未能按名称识别，P1 标定时需手工核对关节名")

        # ------------------------------------------------------------ 5
        stage(5, TOTAL, f"步进仿真 {args.steps} 步")
        try:
            World = import_first(["isaacsim.core.api", "omni.isaac.core"], "World")
            world = World()
            world.reset()
            for _ in range(args.steps):
                world.step(render=not args.gui)
            ok(f"步进完成，仿真时间 {world.current_time:.3f} s")
        except Exception as e:  # noqa: BLE001
            fail(f"步进失败: {e}")
            traceback.print_exc()

        # ------------------------------------------------------------ 6
        stage(6, TOTAL, "保存项目主场景（§14 清单第 2 条）")
        if args.save:
            out_dir = os.path.join(PROJECT_ROOT, "assets", "scenes")
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, "room_debug.usd")
            try:
                st.GetRootLayer().Export(out_path)
                ok(f"已保存 → {out_path}")
            except Exception as e:  # noqa: BLE001
                fail(f"保存失败: {e}")
        else:
            info("未指定 --save，跳过（加 --save 保存为 assets/scenes/room_debug.usd）")

    except Exception as e:  # noqa: BLE001
        fail(f"未捕获异常: {e}")
        traceback.print_exc()

    # ---------------------------------------------------------------- 汇总
    # 必须在 simulation_app.close() 之前打印：close() 会直接结束进程。
    print("\n" + "=" * 62, flush=True)
    if notes:
        print(f"提示 {len(notes)} 项：", flush=True)
        for n in notes:
            print(f"   ⚠️  {n}", flush=True)
    if failures:
        print(f"仿真冒烟测试：❌ 失败（{len(failures)} 项）", flush=True)
        for f in failures:
            print(f"   - {f}", flush=True)
        code = 1
    else:
        print("仿真冒烟测试：✅ 全部通过 —— 仿真可启动，最小场景加载成功", flush=True)
        code = 0
    print("=" * 62, flush=True)
    sys.stdout.flush()

    simulation_app.close()
    return code


if __name__ == "__main__":
    sys.exit(main())
