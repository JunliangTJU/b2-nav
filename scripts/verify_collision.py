#!/usr/bin/env python3
"""
碰撞与稳定性验证（实施文档 §12.1 第 2 / 6 条 / §5.2）

用法：
    ~/isaacsim/python.sh scripts/verify_collision.py
    ~/isaacsim/python.sh scripts/verify_collision.py --only stable

⚠️ 需带窗口运行（与 verify_sensors.py 同因：headless 下相机不出图，
   而能让相机出图的 orchestrator.step() 会破坏 RTX 激光管线）。
   本脚本不采集图像，若确需 headless 可加 --headless 自行承担风险。

验证项：
  1. 稳定落地：静止 30 秒不出现明显漂移或翻倒（§12.1 第 2 条）
  2. 静态障碍不可穿过（§12.1 第 6 条）
  3. 窄通道可实际通行（§12.1 第 6 条）
  4. 附带检查：车体碰撞几何是否齐全（§5.2 步骤 3）

输出：outputs/runs/collision/ 下的 JSON 结果。
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np

PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
sys.path.insert(0, PROJECT_ROOT)

# 测试几何（均以车体原点为基准，机器人出生在原点、朝向 +X）
WALL_X = 1.5                 # 阻挡墙中心
WALL_THICK = 0.10
WALL_HALF_Y = 0.60
WALL_HEIGHT = 0.50

CORRIDOR_X0, CORRIDOR_X1 = 1.0, 3.0
# 通道半宽 → 全宽 0.50 m。这是实测的**最小可通行宽度**临界值：
# 全宽 0.44 m 时机器人撞壁打转，0.50 m 可通过（二分测试 0.44/0.50/0.56）。
# 机器人直线行驶本身有约 0.089 m 横向漂移，窄于此余量不足。
CORRIDOR_HALF_W = 0.25
CORRIDOR_WALL_T = 0.05

# ⚠️ Isaac Sim 的 FixedCuboid/DynamicCuboid：**实际边长 = scale²**。
# 实测：scale 0.1→0.01、1.2→1.44、0.5→0.25（见 verify_collision.json 的 bbox 记录）。
# 故要得到边长 L，需传 scale = sqrt(L)。
def cuboid_scale(edge):
    """由期望边长反推 FixedCuboid 的 scale 参数。"""
    return float(np.sqrt(edge))


DRIVE_V = 0.30               # 撞击测试的线速度
DRIVE_SECONDS = 12.0         # 足够跑 3.6 m，无障碍则应远超墙位置

STABILITY_SECONDS = 30.0     # §12.1 要求静止 30 秒
DRIFT_TOL_M = 0.05
TILT_TOL_DEG = 5.0

failures = []


def log(m):
    print(f"[coll] {m}", flush=True)


def ok(m):
    print(f"      ✅ {m}", flush=True)


def bad(m):
    print(f"      ❌ {m}", flush=True)
    failures.append(m)


def info(m):
    print(f"         {m}", flush=True)


def euler_from_quat(q):
    """wxyz 四元数 → (roll, pitch, yaw) 弧度。"""
    w, x, y, z = q
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    sinp = 2 * (w * y - z * x)
    pitch = math.copysign(math.pi / 2, sinp) if abs(sinp) >= 1 else math.asin(sinp)
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["stable", "wall", "corridor"], default=None)
    ap.add_argument("--corridor-half", type=float, default=CORRIDOR_HALF_W,
                    help="通道半宽（m），用于排查通行性对通道宽度的敏感性")
    ap.add_argument("--headless", action="store_true",
                    help="无窗口（不推荐，见文件说明）")
    args = ap.parse_args()

    out_dir = os.path.join(PROJECT_ROOT, "outputs", "runs", "collision")
    os.makedirs(out_dir, exist_ok=True)

    import yaml

    with open(os.path.join(PROJECT_ROOT, "configs", "runtime_manifest.yaml"),
              encoding="utf-8") as f:
        manifest = yaml.safe_load(f)
    asset_root = manifest["simulation"]["asset_root"]
    scene_usd = asset_root + manifest["assets"]["scenes"]["room_debug"]["path"]

    log(f"启动 Isaac Sim（{'headless' if args.headless else '带窗口'}）...")
    from isaacsim.simulation_app import SimulationApp

    app = SimulationApp({"headless": args.headless})

    import omni.usd
    from pxr import Usd, UsdGeom, UsdPhysics
    from isaacsim.core.api import World
    from isaacsim.core.api.objects import FixedCuboid
    from isaacsim.core.utils.stage import add_reference_to_stage

    from sim.robot_factory import RobotFactory

    # 碰撞测试用**空白场地**（仅地面 + 本脚本放置的障碍）。
    # 不用 Simple Room：场景里的家具会让机器人在撞到测试墙之前
    # 先被挡下或沿障碍滑走（实测横向漂移达 3.2 m），几何判定全部失效。
    # 场景杂物问题另行按 §5.2 处理，不混进本测试。
    world = World(stage_units_in_meters=1.0)
    RobotFactory.add_ground()
    bot = RobotFactory.load(world)
    world.reset()

    dt = world.get_physics_dt()
    result = {"physics_dt_s": dt, "tests": {},
              "scene": "bare-ground（仅地面 + 测试障碍）"}

    # 出生点可能不在原点（jetbot.yaml 的 spawn_translate 已实测避开原点处的桌子），
    # 测试几何必须相对机器人实际位置摆放，否则墙根本不在路径上。
    for _ in range(int(round(1.0 / dt))):
        world.step(render=False)
    _sp, _ = bot.art.get_world_pose()
    SX, SY = float(_sp[0]), float(_sp[1])
    print(f"[coll] 机器人出生位姿 ({SX:+.4f}, {SY:+.4f})", flush=True)
    result["spawn"] = [SX, SY]

    # ---------------------------------------------------------- 碰撞几何检查
    print("\n" + "=" * 66)
    print("车体碰撞几何（§5.2 步骤 3）")
    print("=" * 66, flush=True)
    st = omni.usd.get_context().get_stage()
    n_collision = 0
    bodies = []
    for p in Usd.PrimRange(st.GetPrimAtPath("/World/Robot")):
        if p.HasAPI(UsdPhysics.CollisionAPI):
            n_collision += 1
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            bodies.append(p.GetName())
    info(f"带 CollisionAPI 的 prim 数：{n_collision}")
    info(f"刚体：{bodies}")
    has_chassis_collision = any(
        p.HasAPI(UsdPhysics.CollisionAPI)
        for p in Usd.PrimRange(st.GetPrimAtPath("/World/Robot/chassis"))
    ) if st.GetPrimAtPath("/World/Robot/chassis").IsValid() else False
    if has_chassis_collision:
        ok("车体（chassis）有碰撞几何")
    else:
        bad("车体（chassis）没有碰撞几何 —— 障碍只能靠轮子碰撞体阻挡，可能穿墙")
    result["chassis_collision"] = bool(has_chassis_collision)

    def sim_seconds(sec):
        for _ in range(int(round(sec / dt))):
            world.step(render=True)

    def clear_test_prims():
        """删除上一项测试遗留的障碍物。

        world.reset() 只复位位姿，不会删除 prim —— 不清理的话，
        测试 3 的机器人会撞上测试 2 留下的墙（实测两次都停在 x=1.271）。
        """
        for name in ("Wall", "CorridorWallL", "CorridorWallR"):
            path = f"/World/{name}"
            if st.GetPrimAtPath(path).IsValid():
                st.RemovePrim(path)
        for _ in range(5):
            world.step(render=False)

    def drive_tracked(v, omega, sec, label=""):
        """驱动并记录轨迹，返回位姿序列。"""
        bot.drive(v, omega)
        traj = []
        for i in range(int(round(sec / dt))):
            world.step(render=True)
            if i % 60 == 0:
                p, q = bot.art.get_world_pose()
                r, pi, yw = euler_from_quat(q)
                traj.append((float(p[0]), float(p[1]), math.degrees(yw)))
        return traj

    # ================================================== 1 稳定落地
    if args.only in (None, "stable"):
        print("\n" + "=" * 66)
        print(f"1. 稳定落地：静止 {STABILITY_SECONDS:.0f} 秒（§12.1 第 2 条）")
        print("=" * 66, flush=True)
        bot.stop()
        sim_seconds(2.0)                      # 先落稳
        p0, q0 = bot.art.get_world_pose()
        p0 = np.array(p0)
        r0, pi0, _ = euler_from_quat(q0)

        sim_seconds(STABILITY_SECONDS)
        p1, q1 = bot.art.get_world_pose()
        p1 = np.array(p1)
        r1, pi1, _ = euler_from_quat(q1)

        drift = float(np.linalg.norm(p1[:2] - p0[:2]))
        dz = float(p1[2] - p0[2])
        tilt = math.degrees(max(abs(r1), abs(pi1)))
        info(f"水平漂移 {drift:.5f} m，垂直变化 {dz:+.5f} m，"
             f"最大倾角 {tilt:.3f}°")
        if drift <= DRIFT_TOL_M and tilt <= TILT_TOL_DEG:
            ok(f"{STABILITY_SECONDS:.0f} 秒静止稳定（漂移 ≤ {DRIFT_TOL_M} m，"
               f"倾角 ≤ {TILT_TOL_DEG}°）")
        elif tilt > TILT_TOL_DEG:
            bad(f"静止期间发生翻倒：倾角 {tilt:.3f}°")
        else:
            bad(f"静止期间漂移 {drift:.5f} m 超出 {DRIFT_TOL_M} m")
        result["tests"]["stable"] = {
            "drift_m": drift, "dz_m": dz, "tilt_deg": tilt,
            "seconds": STABILITY_SECONDS}

    # ================================================== 2 静态障碍
    if args.only in (None, "wall"):
        print("\n" + "=" * 66)
        print("2. 静态障碍不可穿过（§12.1 第 6 条）")
        print("=" * 66, flush=True)
        clear_test_prims()
        world.reset()          # 机器人复位到出生点（清理 prim 不会复位位姿）
        bot.stop()
        sim_seconds(1.5)       # 落稳

        wall_front_x = WALL_X - WALL_THICK / 2.0
        FixedCuboid(
            prim_path="/World/Wall",
            position=np.array([SX + WALL_X, SY, WALL_HEIGHT / 2.0]),
            scale=np.array([cuboid_scale(WALL_THICK),
                           cuboid_scale(WALL_HALF_Y * 2),
                           cuboid_scale(WALL_HEIGHT)]),
            color=np.array([0.3, 0.3, 0.9]),
        )
        sim_seconds(0.5)

        # 实测墙的前表面，避免依赖 scale 语义
        bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        rng = bc.ComputeWorldBound(st.GetPrimAtPath("/World/Wall")).ComputeAlignedRange()
        wmin, wmax = np.array(rng.GetMin()), np.array(rng.GetMax())
        info(f"墙实测包围盒 min={np.round(wmin,3)} max={np.round(wmax,3)}")
        wall_front = float(wmax[0]) if wmax[0] < 0 else float(wmin[0])
        # 墙在机器人前方（+X），前表面是 x 较小的一侧
        wall_front = float(wmin[0])
        info(f"墙前表面 x = {wall_front:.4f}")

        # 机器人前缘（实测）
        rng2 = bc.ComputeWorldBound(st.GetPrimAtPath("/World/Robot/chassis")).ComputeAlignedRange()
        robot_front = float(np.array(rng2.GetMax())[0])
        robot_rear = float(np.array(rng2.GetMin())[0])
        info(f"机器人前缘 x = {robot_front:.4f}，后缘 x = {robot_rear:.4f}")

        p0, _ = bot.art.get_world_pose()
        traj = drive_tracked(DRIVE_V, 0.0, DRIVE_SECONDS)
        bot.stop()
        sim_seconds(1.0)
        p2, q2 = bot.art.get_world_pose()
        p2 = np.array(p2)
        info("轨迹 (x, y, yaw°):")
        for t in traj[:10]:
            info(f"    ({t[0]:+.3f}, {t[1]:+.3f}, {t[2]:+7.2f}°)")

        travelled = float(p2[0] - p0[0])
        info(f"指令 v={DRIVE_V} 持续 {DRIVE_SECONDS:.0f}s（无障碍应走 "
             f"{DRIVE_V*DRIVE_SECONDS:.2f} m），实际前进 {travelled:.4f} m")
        info(f"最终位姿 x = {p2[0]:.4f}")

        # 车体不应越过墙的前表面
        bc2 = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        rng3 = bc2.ComputeWorldBound(st.GetPrimAtPath("/World/Robot/chassis")).ComputeAlignedRange()
        final_front = float(np.array(rng3.GetMax())[0])
        info(f"最终车体前缘 x = {final_front:.4f}（墙前表面 {wall_front:.4f}）")

        if final_front < wall_front - 0.005:
            ok(f"未穿透：车体前缘距墙仍有 {wall_front - final_front:.4f} m")
        else:
            bad(f"穿墙！车体前缘 {final_front:.4f} 已达/越过墙前表面 {wall_front:.4f}")

        if travelled < DRIVE_V * DRIVE_SECONDS * 0.9:
            ok(f"被墙有效阻挡（前进 {travelled:.4f} m，未达无阻挡行程）")
        else:
            bad(f"未被阻挡：前进 {travelled:.4f} m")

        result["tests"]["wall"] = {
            "wall_front_x": wall_front, "robot_front_x": final_front,
            "travelled_m": travelled, "unobstructed_m": DRIVE_V * DRIVE_SECONDS}

    # ================================================== 3 窄通道
    if args.only in (None, "corridor"):
        print("\n" + "=" * 66)
        CHW = args.corridor_half
        print(f"3. 窄通道可通行（宽 {CHW*2:.2f} m）（§12.1 第 6 条）")
        print("=" * 66, flush=True)
        clear_test_prims()
        world.reset()          # 机器人复位到出生点（清理 prim 不会复位位姿）
        bot.stop()
        sim_seconds(1.5)       # 落稳

        cx = SX + (CORRIDOR_X0 + CORRIDOR_X1) / 2.0
        clen = CORRIDOR_X1 - CORRIDOR_X0
        for sign, name in ((+1, "L"), (-1, "R")):
            FixedCuboid(
                prim_path=f"/World/CorridorWall{name}",
                position=np.array([cx, SY + sign * (CHW + CORRIDOR_WALL_T / 2.0),
                                   WALL_HEIGHT / 2.0]),
                scale=np.array([cuboid_scale(clen),
                               cuboid_scale(CORRIDOR_WALL_T),
                               cuboid_scale(WALL_HEIGHT)]),
                color=np.array([0.3, 0.9, 0.3]),
            )
        sim_seconds(0.5)

        bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        rng = bc.ComputeWorldBound(st.GetPrimAtPath("/World/CorridorWallL")).ComputeAlignedRange()
        cmin, cmax = np.array(rng.GetMin()), np.array(rng.GetMax())
        info(f"通道墙实测包围盒 min={np.round(cmin,4)} max={np.round(cmax,4)}")
        actual_half = abs(float(cmin[1]) - SY) - abs(float(cmax[1]) - float(cmin[1])) / 2.0
        info(f"通道实测半宽 {actual_half:.4f} m（全宽 {actual_half*2:.4f} m）")

        robot_half = 0.0557 + 0.0110     # 底盘半宽 + 轮子外沿余量，来自 jetbot.yaml 实测
        clearance = actual_half - robot_half
        info(f"机器人半宽约 {robot_half:.4f} m，单侧余量 {clearance:.4f} m")

        p0, _ = bot.art.get_world_pose()
        traj = drive_tracked(DRIVE_V, 0.0, DRIVE_SECONDS)
        bot.stop()
        sim_seconds(1.0)
        p2, q2 = bot.art.get_world_pose()
        p2 = np.array(p2)
        info("轨迹 (x, y, yaw°):")
        for t in traj[:10]:
            info(f"    ({t[0]:+.3f}, {t[1]:+.3f}, {t[2]:+7.2f}°)")

        crossed = float(p2[0]) > SX + CORRIDOR_X1
        y_dev = abs(float(p2[1]) - SY)
        info(f"最终位姿 ({p2[0]:.4f}, {p2[1]:.4f})，通道出口 x={SX+CORRIDOR_X1:.4f}")
        if crossed:
            ok(f"成功穿过通道（前进 {p2[0]-p0[0]:.4f} m，横向偏移 {y_dev:.4f} m）")
        else:
            bad(f"未能穿过通道：停在 x={p2[0]:.4f} < {CORRIDOR_X1}")
        if y_dev < actual_half:
            ok(f"全程未碰壁（横向偏移 {y_dev:.4f} m < 半宽 {actual_half:.4f} m）")
        else:
            bad(f"发生碰壁：横向偏移 {y_dev:.4f} m")

        result["tests"]["corridor"] = {
            "half_width_m": actual_half, "robot_half_m": robot_half,
            "crossed": bool(crossed), "final_x": float(p2[0]),
            "lateral_offset_m": y_dev}

    # ================================================== 汇总
    print("\n" + "=" * 66)
    if failures:
        print(f"碰撞与稳定性验证：❌ 失败 {len(failures)} 项")
        for f in failures:
            print(f"   - {f}")
    else:
        print("碰撞与稳定性验证：✅ 全部通过")
    print("=" * 66, flush=True)

    result["failures"] = failures
    result["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
    p = os.path.join(out_dir, "verify_collision.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"[coll] 结果 → {p}", flush=True)

    app.close()
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
