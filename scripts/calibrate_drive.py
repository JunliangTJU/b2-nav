#!/usr/bin/env python3
"""
JetBot 差速驱动标定与验证（实施文档 §6.1 / §6.2）

用法：
    ~/isaacsim/python.sh scripts/calibrate_drive.py --measure   # 只测几何参数
    ~/isaacsim/python.sh scripts/calibrate_drive.py --sign      # 关节符号映射
    ~/isaacsim/python.sh scripts/calibrate_drive.py --motion    # 六项运动验证
    ~/isaacsim/python.sh scripts/calibrate_drive.py --all       # 全部

文档要求（§6.2）：
  - 数值从实际资产读取并记录，不把其他机器人示例参数直接复制进来
  - 用单轮测试确定 USD 关节符号映射（公式假设两轮正方向均对应前进）
  - 依次验证静止、直行、左右转弯、原地旋转、停止和重置
  - 检查空指令或过期指令是否归零，避免暂停和恢复后沿用旧动作

结论输出到 outputs/runs/ 下，供 configs/robots/jetbot.yaml 采用。
"""

import argparse
import importlib
import json
import math
import os
import sys
import time

PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
MANIFEST_PATH = os.path.join(PROJECT_ROOT, "configs", "runtime_manifest.yaml")

ROBOT_PRIM = "/World/Robot"
GROUND_PRIM = "/World/GroundPlane"

# 关节名从 configs/robots/jetbot.yaml 读取，避免更换资产后硬编码失效
def _load_joint_names():
    import yaml
    with open(os.path.join(PROJECT_ROOT, "configs", "robots", "jetbot.yaml"),
              encoding="utf-8") as f:
        j = yaml.safe_load(f)["joints"]
    return j["left"], j["right"]


LEFT_JOINT, RIGHT_JOINT = _load_joint_names()

failures = []


def log(m):
    print(f"[calib] {m}", flush=True)


def ok(m):
    print(f"      ✅ {m}", flush=True)


def bad(m):
    print(f"      ❌ {m}", flush=True)
    failures.append(m)


def info(m):
    print(f"         {m}", flush=True)


def imp(names, attr=None):
    """按顺序尝试多个模块路径（兼容新旧命名空间）。"""
    last = None
    for n in names:
        try:
            m = importlib.import_module(n)
            return getattr(m, attr) if attr else m
        except Exception as e:  # noqa: BLE001
            last = e
    raise ImportError(f"{names} 均不可用: {last}")


def load_manifest():
    import yaml

    with open(MANIFEST_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


# ============================================================== 1. 几何参数测量
def _find_wheel_geometry(stage, wheel_root):
    """在轮子链接下查找视觉几何体（兼容不同资产的层级差异）。"""
    from pxr import Usd, UsdGeom

    root = stage.GetPrimAtPath(wheel_root)
    if not root or not root.IsValid():
        return None
    best = None
    for p in Usd.PrimRange(root):
        if p.IsA(UsdGeom.Mesh) or p.IsA(UsdGeom.Cylinder):
            # 优先取名字里带 wheel 的；否则取第一个
            if "wheel" in p.GetName().lower() and best is None:
                best = p
            elif best is None:
                best = p
    return best


def measure(stage):
    """从世界坐标包围盒测量轮半径与轮距。

    注意：关节锚点间距 (localPos0) 与车轮实体间距不一致（实测差约 20%），
    差速运动学需要的是车轮接触平面间距，故以几何包围盒实测为准。
    """
    from pxr import Usd, UsdGeom

    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]
    )

    res = {"meters_per_unit": UsdGeom.GetStageMetersPerUnit(stage)}

    for side in ("left", "right"):
        # 轮子的视觉网格路径因资产而异（旧资产 {side}_wheel/{side}_wheel，
        # 新资产 {side}_wheel/visuals），改为在轮子链接下自动查找几何体。
        prim = _find_wheel_geometry(stage, f"{ROBOT_PRIM}/{side}_wheel")
        if prim is None:
            bad(f"{side}_wheel 下未找到几何体")
            continue
        rng = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        mn, mx = rng.GetMin(), rng.GetMax()
        size = [mx[i] - mn[i] for i in range(3)]
        center = [(mx[i] + mn[i]) / 2 for i in range(3)]
        res[side] = {
            "size": size,
            "center": center,
            # 轮轴沿 Y（轮宽在 Y，直径在 X-Z 平面）
            "radius_x": size[0] / 2,
            "radius_z": size[2] / 2,
            "width_y": size[1],
        }

    # 关节锚点（用于对比，不作为差速参数）
    from pxr import UsdPhysics

    joints = {}
    for jn in (LEFT_JOINT, RIGHT_JOINT):
        p = stage.GetPrimAtPath(f"{ROBOT_PRIM}/{jn}")
        if p and p.IsValid():
            j = UsdPhysics.Joint(p)
            lp = j.GetLocalPos0Attr().Get()
            ax = p.GetAttribute("physics:axis")
            joints[jn] = {
                "local_pos0": tuple(lp) if lp is not None else None,
                "axis": ax.Get() if ax and ax.IsValid() else None,
            }
    res["joints"] = joints

    # ---- 汇总 ----
    if "left" in res and "right" in res:
        r = (res["left"]["radius_x"] + res["left"]["radius_z"] +
             res["right"]["radius_x"] + res["right"]["radius_z"]) / 4
        b = abs(res["left"]["center"][1] - res["right"]["center"][1])
        res["r"] = r
        res["b"] = b

        print("\n" + "=" * 66)
        print("几何参数（世界坐标包围盒实测）")
        print("=" * 66)
        info(f"轮半径 r      : {r:.6f} m   (直径 {2*r:.6f} m)")
        info(f"轮距   b      : {b:.6f} m   (车轮中心平面间距)")
        info(f"轮宽          : {res['left']['width_y']:.6f} m")
        info(f"左轮中心 Y    : {res['left']['center'][1]:+.6f} m")
        info(f"右轮中心 Y    : {res['right']['center'][1]:+.6f} m")

        # 关节锚点对照
        jl = joints.get(LEFT_JOINT, {}).get("local_pos0")
        jr = joints.get(RIGHT_JOINT, {}).get("local_pos0")
        if jl and jr:
            b_joint = math.dist(jl, jr)
            info(f"关节锚点间距  : {b_joint:.6f} m  ← 与几何轮距差 "
                 f"{abs(b - b_joint)/b*100:.1f}%，不用作差速参数")
        print("=" * 66)
    return res


# ============================================================== 2. 仿真环境
def build_world():
    World = imp(["isaacsim.core.api", "omni.isaac.core"], "World")
    world = World(stage_units_in_meters=1.0)
    world.reset()
    return world


def add_ground():
    GP = imp(["isaacsim.core.api.objects", "omni.isaac.core.objects"], "GroundPlane")
    GP(prim_path=GROUND_PRIM, z_position=0.0)


def make_articulation(world):
    """创建并注册 articulation。

    必须通过 world.scene.add() 注册：手工 new 出来的 articulation 不归 World 管理，
    world.reset() 不会恢复它的关节状态与位姿（实测表现为重置后位姿残留 0.108 m、
    关节句柄失效返回 None）。§12.1 要求连续 10 次回合重置干净，故必须注册。
    """
    Art = imp(
        ["isaacsim.core.prims", "omni.isaac.core.articulations"],
        "SingleArticulation",
    )
    art = Art(prim_path=ROBOT_PRIM, name="jetbot")
    world.scene.add(art)
    return art


def dof_index(art, name):
    names = list(art.dof_names)
    if name not in names:
        raise KeyError(f"关节 {name} 不在 dof_names={names}")
    return names.index(name)


def spin(art, world, left_idx, right_idx, wl, wr, steps, dt):
    """给两轮设定角速度并步进，返回起止位姿。"""
    import numpy as np

    art.set_joint_velocities(np.array([wl if i == left_idx else
                                       (wr if i == right_idx else 0.0)
                                       for i in range(art.num_dof)]))
    p0, q0 = art.get_world_pose()
    for _ in range(steps):
        world.step(render=False)
    p1, q1 = art.get_world_pose()
    return (np.array(p0), np.array(q0)), (np.array(p1), np.array(q1))


def yaw_of(quat):
    """从 wxyz 四元数取偏航角。"""
    w, x, y, z = quat
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def norm_angle(a):
    while a > math.pi:
        a -= 2 * math.pi
    while a < -math.pi:
        a += 2 * math.pi
    return a


# ============================================================== 3. 符号映射
def sign_test(art, world, li, ri, b, r, dt, steps=90):
    print("\n" + "=" * 66)
    print("关节符号映射测试（§6.2：公式假设两轮正方向均对应前进）")
    print("=" * 66)

    results = {}

    # 测试 A：两轮同为正 → 前进 or 后退？
    (p0, q0), (p1, q1) = spin(art, world, li, ri, +2.0, +2.0, steps, dt)
    d = p1 - p0
    yaw = norm_angle(yaw_of(q1) - yaw_of(q0))
    # 车体初始朝向近似 +X（Z 轴 up）；用位移在初始朝向上的投影判断前后
    import numpy as np

    fwd = np.array([math.cos(yaw_of(q0)), math.sin(yaw_of(q0)), 0.0])
    proj = float(np.dot(d, fwd))
    info(f"两轮 +2.0 rad/s 同向：位移投影 {proj:+.5f} m，偏航 {math.degrees(yaw):+.2f}°")

    if abs(proj) < 1e-4:
        bad("两轮同向指令未产生位移 —— 驱动未生效或轮子打滑")
        results["forward_sign"] = None
    elif proj > 0:
        ok("两轮同正 = 前进（符号与公式一致，无需翻转）")
        results["forward_sign"] = +1
    else:
        ok("两轮同正 = 后退 → 需整体翻转符号")
        results["forward_sign"] = -1

    # 测试 B：角速度符号映射。
    # 公式 right-left = +2ω·r/b，故 (左正, 右负) 对应 ω<0，即顺时针（负偏航）。
    # 若实测为负偏航 → 与公式一致，无需翻转。
    (p0, q0), (p1, q1) = spin(art, world, li, ri, +0.0, +0.0, 5, dt)  # 复位速度
    (p0, q0), (p1, q1) = spin(art, world, li, ri, +2.0, -2.0, steps, dt)
    yaw = norm_angle(yaw_of(q1) - yaw_of(q0))
    # 理论值，用于定量核对 b 的取值
    omega_pred = r * (-2.0 - 2.0) / b
    yaw_pred = omega_pred * steps * dt
    info(f"左+2.0 右-2.0：偏航 {math.degrees(yaw):+.2f}°"
         f"（按 b={b:.4f} 理论 {math.degrees(yaw_pred):+.2f}°）")
    if abs(yaw) < 1e-4:
        bad("原地旋转指令未产生偏航")
        results["turn_sign"] = None
    elif yaw < 0:
        ok("左正右负 = 顺时针（负偏航）—— 与公式一致，无需翻转")
        results["turn_sign"] = +1
    else:
        ok("左正右负 = 逆时针 —— 与公式相反，角速度符号需翻转")
        results["turn_sign"] = -1

    print("=" * 66)
    return results


# ============================================================== 4. 运动验证
def motion_test(art, world, li, ri, b, r, sign, dt, stage, steps=120):
    """§6.2 七项验证：静止、直行、左转、右转、原地旋转、停止、重置。"""
    print("\n" + "=" * 66)
    print("运动验证（§6.2：静止、直行、左右转弯、原地旋转、停止、重置）")
    print("=" * 66)

    fs = sign.get("forward_sign") or 1

    def set_wheels(wl, wr):
        import numpy as np

        v = [0.0] * art.num_dof
        v[li] = wl
        v[ri] = wr
        art.set_joint_velocities(np.array(v))

    def settle(n=150):
        """清零并步进，让残余动量衰减 —— 否则上一项的动量会污染下一项测量。"""
        set_wheels(0.0, 0.0)
        for _ in range(n):
            world.step(render=False)

    def drive(v, omega, n=steps):
        wl = fs * (v - omega * b / 2) / r
        wr = fs * (v + omega * b / 2) / r
        (p0, q0), (p1, q1) = spin(art, world, li, ri, wl, wr, n, dt)
        return p0, q0, p1, q1, wl, wr

    # 先重置回初始状态再取基准位姿。
    # 否则基准会带着前面符号测试留下的位移（实测 0.101 m），
    # 导致"重置后偏差"看起来很大，而其实重置是正确的。
    world.reset()
    settle()
    start_pose = art.get_world_pose()

    # ---- 1 静止 ----
    p0, q0, p1, q1, _, _ = drive(0.0, 0.0, 60)
    moved = math.dist(p0, p1)
    dyaw = math.degrees(abs(norm_angle(yaw_of(q1) - yaw_of(q0))))
    if moved < 1e-3 and dyaw < 0.1:
        ok(f"静止：位移 {moved:.6f} m，偏航 {dyaw:.4f}°")
    else:
        bad(f"静止指令下仍在动：位移 {moved:.6f} m，偏航 {dyaw:.4f}°")

    # ---- 2 直行 ----
    p0, q0, p1, q1, wl, wr = drive(0.25, 0.0)
    d = p1 - p0
    dyaw = math.degrees(abs(norm_angle(yaw_of(q1) - yaw_of(q0))))
    dist = math.hypot(d[0], d[1])
    expect = 0.25 * steps * dt
    info(f"直行 v=0.25：轮速 L={wl:+.3f} R={wr:+.3f} rad/s")
    info(f"        位移 {dist:.4f} m（理论 {expect:.4f} m，误差 {abs(dist-expect)/expect*100:.1f}%），偏航 {dyaw:.2f}°")
    if dist > 0.7 * expect and dyaw < 10:
        ok("直行符合预期")
    else:
        bad(f"直行异常：位移 {dist:.4f} m，偏航 {dyaw:.2f}°")

    # ---- 3/4 左转 / 右转 ----
    for label, omega, want_positive in (("左转", +0.5, True), ("右转", -0.5, False)):
        settle()
        p0, q0, p1, q1, wl, wr = drive(0.20, omega)
        dyaw = norm_angle(yaw_of(q1) - yaw_of(q0))
        dist = math.dist(p0, p1)
        info(f"{label} v=0.20 ω={omega:+.2f}：轮速 L={wl:+.3f} R={wr:+.3f} rad/s")
        info(f"        偏航 {math.degrees(dyaw):+.2f}°，位移 {dist:.4f} m")
        if dist > 0.05 and ((dyaw > 0) == want_positive) and abs(dyaw) > 0.1:
            ok(f"{label}方向正确（{'正' if want_positive else '负'}偏航）")
        else:
            bad(f"{label}异常：偏航 {math.degrees(dyaw):+.2f}°，位移 {dist:.4f} m")

    # ---- 5 原地旋转 ----
    settle()
    p0, q0, p1, q1, wl, wr = drive(0.0, 1.0)
    dyaw = norm_angle(yaw_of(q1) - yaw_of(q0))
    drift = math.dist(p0, p1)
    info(f"原地旋转 ω=1.0：轮速 L={wl:+.3f} R={wr:+.3f} rad/s")
    info(f"        偏航 {math.degrees(dyaw):+.2f}°（理论 {math.degrees(1.0*steps*dt):+.2f}°），位移 {drift:.4f} m")
    if abs(dyaw) > 0.3 and drift < 0.15:
        ok("原地旋转符合预期")
    else:
        bad(f"原地旋转异常：偏航 {math.degrees(dyaw):.2f}°，位移 {drift:.4f} m")

    # ---- 6 停止 ----
    set_wheels(0.0, 0.0)
    for _ in range(90):
        world.step(render=False)
    pa, _ = art.get_world_pose()
    for _ in range(60):
        world.step(render=False)
    pb, _ = art.get_world_pose()
    coast = math.dist(pa, pb)
    if coast < 1e-3:
        ok(f"停止：停稳后位移 {coast:.6f} m")
    else:
        bad(f"停止后仍在滑行：{coast:.6f} m")

    # ---- 7 空指令 / 过期指令归零（§6.2 明确要求）----
    import numpy as np

    set_wheels(3.0, 3.0)
    for _ in range(30):
        world.step(render=False)
    v_cmd = np.array(art.get_joint_velocities()).copy()

    set_wheels(0.0, 0.0)
    traj = []
    prev_pos = None
    pos_travel = 0.0
    for i in range(180):
        world.step(render=False)
        pos = np.array(art.get_joint_positions())
        if prev_pos is not None:
            pos_travel += float(np.abs(pos - prev_pos).max())
        prev_pos = pos
        if i % 20 == 0:
            vmax = float(np.abs(np.array(art.get_joint_velocities())).max())
            traj.append((i, vmax, pos_travel))

    nonzero = traj[-1][1]
    info("空指令速度轨迹（步: |关节速度| rad/s / 累计关节转角 rad）:")
    info("        " + "  ".join(f"{s}:{v:.4f}/{p:.3f}" for s, v, p in traj))
    info(f"        （清零前实测 {float(np.abs(v_cmd).max()):.4f} rad/s）")

    # 判据：关节是否真的在持续转动。若 180 步累计转角极小，
    # 说明速度读数只是求解器残差，轮子实际并未被旧指令驱动。
    if nonzero < 0.05:
        ok(f"空指令归零：180 步后最大关节速度 {nonzero:.5f} rad/s")
    elif pos_travel < 0.05:
        ok(f"空指令已归零：速度读数残留 {nonzero:.5f} rad/s，"
           f"但 180 步累计关节转角仅 {pos_travel:.4f} rad → 轮子未实际转动")
    else:
        bad(f"空指令未归零：180 步后仍为 {nonzero:.5f} rad/s，"
            f"累计转角 {pos_travel:.3f} rad（暂停/恢复后会沿用旧动作）")

    # ---- 8 重置（§12.1：连续 10 次回合重置，无重复机器人 / 残留障碍 / 旧动作 / 重复订阅）----
    from pxr import Usd, UsdPhysics

    world.reset()
    settle(150)          # 与初始基准同样沉降 150 步，保证对比对等
    p_reset, _ = art.get_world_pose()
    d = p_reset - start_pose[0]
    dr = math.dist(start_pose[0], p_reset)
    info(f"重置后位姿偏差：Δx={d[0]:+.4f} Δy={d[1]:+.4f} Δz={d[2]:+.4f}  |Δ|={dr:.4f} m")

    def count(world_prim):
        n_robot = sum(1 for p in Usd.PrimRange(world_prim) if p.GetName() == "Robot")
        rp = stage.GetPrimAtPath(ROBOT_PRIM)
        n_body = sum(1 for p in Usd.PrimRange(rp)
                     if p.HasAPI(UsdPhysics.RigidBodyAPI)) if rp and rp.IsValid() else 0
        return n_robot, n_body

    def safe_jv():
        """world.reset() 后未注册到 scene 的 articulation 句柄会失效，返回 None。"""
        try:
            v = art.get_joint_velocities()
            return None if v is None else float(np.abs(np.array(v)).max())
        except Exception:  # noqa: BLE001
            return None

    def hard_reset():
        """articulation 已注册到 world.scene，world.reset() 会一并恢复其状态。"""
        world.reset()
        for _ in range(5):
            world.step(render=False)

    wp = stage.GetPrimAtPath("/World")
    # 刚体数不做硬编码（不同资产的链接数不同），改为要求跨重置**稳定**
    _nr0, _nb0 = count(wp)
    print(f"      （基线：机器人 {_nr0} 个，刚体 {_nb0} 个）", flush=True)
    clean = 0
    worst_jv = 0.0
    worst_travel = 0.0
    stale_reads = 0
    import numpy as np

    for i in range(10):
        hard_reset()
        # 每个回合先动一下再重置，模拟真实回合，暴露"旧动作残留"
        set_wheels(4.0, 4.0)
        for _ in range(15):
            world.step(render=False)
        hard_reset()

        # 与"空指令"测试同样严谨：速度读数可能有求解器残差，
        # 必须同时看关节是否真的转过，才能判定是否沿用了旧动作。
        p_prev = np.array(art.get_joint_positions())
        for _ in range(10):
            world.step(render=False)
        travel = float(np.abs(np.array(art.get_joint_positions()) - p_prev).max())

        nr, nb = count(wp)
        jv = safe_jv()
        if jv is None:
            stale_reads += 1
        else:
            worst_jv = max(worst_jv, jv)
        worst_travel = max(worst_travel, travel)
        if nr == _nr0 and nb == _nb0:
            clean += 1

    if clean == 10:
        ok(f"连续 10 次重置：机器人 {_nr0} 个 / 刚体 {_nb0} 个，跨重置稳定无累积")
    else:
        bad(f"连续 10 次重置中仅 {clean} 次与基线一致（存在重复或残留）")

    if stale_reads:
        bad(f"重置后 articulation 句柄失效 {stale_reads}/10 次")
    elif worst_travel < 0.02:
        ok(f"重置后无旧动作残留：关节速度读数 {worst_jv:.5f} rad/s，"
           f"重置后 10 步累计转角仅 {worst_travel:.5f} rad")
    else:
        bad(f"重置后仍沿用旧动作：10 步内关节转过 {worst_travel:.4f} rad")

    if dr < 0.02:
        ok(f"重置位姿：回到初始位置，偏差 {dr:.4f} m")
    else:
        bad(f"重置后位姿偏差 {dr:.4f} m（>2cm，重置不干净，需排查）")

    print("=" * 66)


# ============================================================== 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--measure", action="store_true")
    ap.add_argument("--sign", action="store_true")
    ap.add_argument("--motion", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--save", action="store_true", help="结果写入 outputs/runs/")
    args = ap.parse_args()

    if not any([args.measure, args.sign, args.motion, args.all]):
        args.measure = True
    if args.all:
        args.measure = args.sign = args.motion = True
    if args.motion:
        args.sign = True

    manifest = load_manifest()
    asset_root = manifest["simulation"]["asset_root"]
    robot_usd = asset_root + manifest["assets"]["robots"]["jetbot"]["path"]

    log("启动 Isaac Sim（无界面）...")
    from isaacsim.simulation_app import SimulationApp

    app = SimulationApp({"headless": True})
    log("启动完成")

    import omni.usd
    from isaacsim.core.utils.stage import add_reference_to_stage

    st = omni.usd.get_context().get_stage()
    out = {}

    try:
        add_ground()
        add_reference_to_stage(usd_path=robot_usd, prim_path=ROBOT_PRIM)
        for _ in range(5):
            app.update()

        res = measure(st)
        out["geometry"] = res

        if args.sign or args.motion:
            world = build_world()

            art = make_articulation(world)
            li = dof_index(art, LEFT_JOINT)
            ri = dof_index(art, RIGHT_JOINT)
            info(f"dof_names = {list(art.dof_names)}")

            dt = world.get_physics_dt()
            info(f"physics_dt = {dt:.6f} s ({1/dt:.1f} Hz)")

            if args.sign:
                # 不设回退默认值：若几何参数测不到，直接报错而不是
                # 悄悄用旧资产的数值（换资产后那样会得到错误的结论）
                if not (res.get("b") and res.get("r")):
                    bad("几何参数未测到，无法进行符号测试")
                else:
                    out["sign"] = sign_test(art, world, li, ri,
                                            res["b"], res["r"], dt)
            if args.motion:
                b = res.get("b")
                r = res.get("r")
                if not (b and r):
                    bad("缺少 b 或 r，无法进行运动验证")
                else:
                    motion_test(art, world, li, ri, b, r, out.get("sign", {}), dt, st)

    except Exception as e:  # noqa: BLE001
        import traceback

        bad(f"异常: {e}")
        traceback.print_exc()
    finally:
        print("\n" + "=" * 66)
        if failures:
            print(f"标定结果：❌ 失败 {len(failures)} 项")
            for f in failures:
                print(f"   - {f}")
        else:
            print("标定结果：✅ 全部通过")
        print("=" * 66, flush=True)

        if args.save:
            d = os.path.join(PROJECT_ROOT, "outputs", "runs")
            os.makedirs(d, exist_ok=True)
            fp = os.path.join(d, f"calibrate_drive_{time.strftime('%Y%m%d_%H%M%S')}.json")
            try:
                with open(fp, "w", encoding="utf-8") as f:
                    json.dump({"results": out, "failures": failures},
                              f, ensure_ascii=False, indent=2, default=str)
                print(f"[calib] 已保存 → {fp}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[calib] 保存失败: {e}", flush=True)

    app.close()
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
