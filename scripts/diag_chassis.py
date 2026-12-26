#!/usr/bin/env python3
"""
底盘最小复现与仪表化诊断（排查方案 §5.1 / §5.2 / §5.3 / §6）

独立最小场景：平地 + 原始 JetBot + 直接轮速控制 + 全量状态记录。
不加载办公室/仓库/传感器支架，避免附加刚体干扰。

关键设计（方案 §5.2）：同时记录**目标轮速**与**实际轮速**，
并用**实际轮转角**反算理想偏航：

    delta_yaw_ideal = (r_R·Δq_R − r_L·Δq_L) / b

这样能把两件事分开：
  - 驱动没跟上指令（实际轮速 ≠ 目标轮速）
  - 轮地运动偏差（实际偏航 ≠ 由实际轮转角算出的理想偏航）

用法：
    ~/isaacsim/python.sh scripts/diag_chassis.py --config A        # 原始资产
    ~/isaacsim/python.sh scripts/diag_chassis.py --config A --repeat 3
    ~/isaacsim/python.sh scripts/diag_chassis.py --no-contact     # §5.3 无接触测试

输出：outputs/runs/chassis/<config>_<时间戳>.json，含方案 §6 约定的字段表。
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

def _load_robot_cfg():
    """从 configs/robots/jetbot.yaml 读几何参数与关节名 ——
    换资产后这里的数值会变，不能硬编码。"""
    import yaml
    with open(os.path.join(PROJECT_ROOT, "configs", "robots", "jetbot.yaml"),
              encoding="utf-8") as f:
        j = yaml.safe_load(f)
    g = j["geometry"]
    return (float(g["wheel_radius_m"]), float(g["wheel_separation_m"]),
            j["joints"]["left"], j["joints"]["right"])


R_WHEEL, B_WHEEL, LEFT_JOINT, RIGHT_JOINT = _load_robot_cfg()

# 方案 §6 的四个动作
COMMANDS = [
    ("forward", +1.694, +1.694),
    ("backward", -1.694, -1.694),
    ("spin_cw", +1.694, -1.694),
    ("spin_ccw", -1.694, +1.694),
]


def unwrap(seq):
    out = [seq[0]]
    for v in seq[1:]:
        d = v - out[-1]
        while d > math.pi:
            d -= 2 * math.pi
        while d < -math.pi:
            d += 2 * math.pi
        out.append(out[-1] + d)
    return out


def yaw_from_quat(q):
    """q = (w,x,y,z)，yaw = atan2(2(wz+xy), 1-2(y²+z²))"""
    w, x, y, z = q
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def rpy_from_quat(q):
    w, x, y, z = q
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    sinp = 2.0 * (w * y - z * x)
    pitch = math.copysign(math.pi / 2, sinp) if abs(sinp) >= 1 else math.asin(sinp)
    return roll, pitch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="A", help="配置标识（方案 §6 的 A~F）")
    ap.add_argument("--repeat", type=int, default=2, help="每个动作重复次数")
    ap.add_argument("--duration", type=float, default=3.0, help="每次动作的仿真时长(s)")
    ap.add_argument("--settle", type=float, default=2.0, help="动作前落稳时长(s)")
    ap.add_argument("--no-contact", action="store_true",
                    help="§5.3 无接触测试：关重力并抬离地面，只测轮子转不转")
    ap.add_argument("--cmd-api", choices=["velocities", "targets"], default="velocities",
                    help="velocities=set_joint_velocities（写状态）；"
                         "targets=set_joint_velocity_targets（设驱动目标）")
    ap.add_argument("--damping", type=float, default=None,
                    help="单变量实验：覆盖车轮关节的速度驱动增益（默认保持资产原值）")
    ap.add_argument("--headless", action="store_true")
    args = ap.parse_args()

    out_dir = os.path.join(PROJECT_ROOT, "outputs", "runs", "chassis")
    os.makedirs(out_dir, exist_ok=True)

    print(f"[diag] 启动 Isaac Sim（config={args.config}）...", flush=True)
    from isaacsim.simulation_app import SimulationApp

    app = SimulationApp({"headless": args.headless})

    import importlib

    import omni.timeline
    from isaacsim.core.api import World
    from isaacsim.core.utils.stage import add_reference_to_stage

    # ---- 最小场景：只有机器人与平地 ----
    manifest_path = os.path.join(PROJECT_ROOT, "configs", "runtime_manifest.yaml")
    import yaml

    with open(manifest_path, encoding="utf-8") as f:
        manifest = yaml.safe_load(f)
    root = manifest["simulation"]["asset_root"]
    robot_usd = root + manifest["assets"]["robots"]["jetbot"]["path"]

    print(f"[diag] 资产: {robot_usd}", flush=True)
    print(f"[diag] Isaac Sim: {manifest['simulation']['isaac_sim']['version']}",
          flush=True)

    world = World(stage_units_in_meters=1.0)
    from isaacsim.core.api.objects import GroundPlane

    GroundPlane(prim_path="/World/GroundPlane", z_position=0.0)
    add_reference_to_stage(usd_path=robot_usd, prim_path="/World/Robot")

    # ⚠️ 驱动参数必须在 articulation 初始化**之前**改，
    # 否则物理视图已建立，改动不生效（此前替换碰撞体时踩过同一个坑）。
    from pxr import Usd, UsdPhysics

    st0 = omni.usd.get_context().get_stage()
    if args.damping is not None:
        n = 0
        for _p in Usd.PrimRange(st0.GetPrimAtPath("/World/Robot")):
            if str(_p.GetTypeName()) == "PhysicsRevoluteJoint":
                _d = UsdPhysics.DriveAPI.Get(_p, "angular")
                if _d:
                    old = _d.GetDampingAttr().Get()
                    _d.GetDampingAttr().Set(args.damping)
                    print(f"[diag] 驱动增益 {_p.GetName()}: damping {old} → {args.damping}",
                          flush=True)
                    n += 1
        print(f"[diag] 共修改 {n} 个关节", flush=True)

    Art = None
    for m in ("isaacsim.core.prims", "omni.isaac.core.articulations"):
        try:
            Art = getattr(importlib.import_module(m), "SingleArticulation")
            break
        except Exception:  # noqa: BLE001
            pass
    art = Art(prim_path="/World/Robot", name="jetbot")
    world.scene.add(art)
    world.reset()
    omni.timeline.get_timeline_interface().play()
    dt = world.get_physics_dt()

    names = list(art.dof_names)
    li, ri = names.index(LEFT_JOINT), names.index(RIGHT_JOINT)
    print(f"[diag] dof_names={names}  L={li} R={ri}", flush=True)
    print(f"[diag] physics_dt={dt:.6f}s  ({1/dt:.1f} Hz)", flush=True)
    print(f"[diag] r={R_WHEEL:.6f}  b={B_WHEEL:.6f}", flush=True)
    print(f"[diag] 预期：两轮 1.694 rad/s 反向 → 偏航率 "
          f"{math.degrees(R_WHEEL*2*1.694/B_WHEEL):.2f} °/s", flush=True)

    # ---- 质量/惯量记录（方案 §5.4 第 9 条）----
    mass_info = {}
    try:
        from pxr import Usd, UsdPhysics

        st = art.stage if hasattr(art, "stage") else None
        import omni.usd

        st = omni.usd.get_context().get_stage()
        for p in Usd.PrimRange(st.GetPrimAtPath("/World/Robot")):
            if p.HasAPI(UsdPhysics.MassAPI):
                m = UsdPhysics.MassAPI(p)
                mass_info[str(p.GetPath())] = {
                    "mass": m.GetMassAttr().Get(),
                    "centerOfMass": tuple(m.GetCenterOfMassAttr().Get())
                    if m.GetCenterOfMassAttr().Get() else None,
                    "diagonalInertia": tuple(m.GetDiagonalInertiaAttr().Get())
                    if m.GetDiagonalInertiaAttr().Get() else None,
                }
        # 关节信息
        for p in Usd.PrimRange(st.GetPrimAtPath("/World/Robot")):
            if str(p.GetTypeName()) in ("PhysicsRevoluteJoint",):
                j = UsdPhysics.Joint(p)
                mass_info.setdefault("joints", {})[p.GetName()] = {
                    "axis": p.GetAttribute("physics:axis").Get()
                    if p.GetAttribute("physics:axis") else None,
                    "localPos0": tuple(j.GetLocalPos0Attr().Get())
                    if j.GetLocalPos0Attr().Get() else None,
                    "localPos1": tuple(j.GetLocalPos1Attr().Get())
                    if j.GetLocalPos1Attr().Get() else None,
                }
    except Exception as e:  # noqa: BLE001
        mass_info["error"] = str(e)

    print("\n[diag] ===== 质量/惯量/关节 =====", flush=True)
    for k, v in mass_info.items():
        print(f"[diag] {k}: {v}", flush=True)

    def set_wheels(wl, wr):
        v = np.zeros(art.num_dof)
        v[li] = wl
        v[ri] = wr
        if args.cmd_api == "targets":
            art.set_joint_velocity_targets(v)
        else:
            art.set_joint_velocities(v)

    def state():
        p, q = art.get_world_pose()
        jp = np.array(art.get_joint_positions(), dtype=np.float64)
        jv = np.array(art.get_joint_velocities(), dtype=np.float64)
        q = tuple(float(x) for x in q)
        return {
            "x": float(p[0]), "y": float(p[1]), "z": float(p[2]),
            "yaw": yaw_from_quat(q), "roll": rpy_from_quat(q)[0],
            "pitch": rpy_from_quat(q)[1],
            "qL": float(jp[li]), "qR": float(jp[ri]),
            "vL": float(jv[li]), "vR": float(jv[ri]),
        }

    def step_for(sec, record=None):
        n = int(round(sec / dt))
        for _ in range(n):
            world.step(render=False)
            if record is not None:
                record.append(state())

    # ---- 无接触准备（方案 §5.3）----
    if args.no_contact:
        print("\n[diag] 无接触模式：关闭重力并抬离地面", flush=True)
        from pxr import Gf, Usd, UsdGeom

        import omni.usd

        st = omni.usd.get_context().get_stage()
        # 顺序很重要：先关重力与 reset，再把机器人抬离地面 ——
        # 反过来做的话 world.reset() 会把它复位回地面。
        for p in Usd.PrimRange(st.GetPseudoRoot()):
            if str(p.GetTypeName()) == "PhysicsScene":
                m = p.GetAttribute("physics:gravityMagnitude")
                if m and m.IsValid():
                    print(f"[diag] 重力幅值原为 {m.Get()} → 置 0", flush=True)
                    m.Set(0.0)
        world.reset()
        x = UsdGeom.Xformable(st.GetPrimAtPath("/World/Robot"))
        ops = {o.GetOpName(): o for o in x.GetOrderedXformOps()}
        (ops.get("xformOp:translate") or x.AddTranslateOp()).Set(Gf.Vec3d(0, 0, 0.30))
        step_for(1.5)
        _s = state()
        print(f"[diag] 抬升后车体高度 z={_s['z']:.4f}（应明显高于 0.0335）", flush=True)

    trials = []
    for rep in range(args.repeat):
        for cname, wl, wr in COMMANDS:
            # 每次试验从同一初始状态开始（方案 §5.1）
            set_wheels(0.0, 0.0)
            step_for(args.settle)
            s0 = state()
            rec = []
            set_wheels(wl, wr)
            step_for(args.duration, rec)
            set_wheels(0.0, 0.0)
            step_for(1.0)
            s1 = state()

            # 实际累计转角（真实关节读数差）
            dqL = s1["qL"] - s0["qL"]
            dqR = s1["qR"] - s0["qR"]
            # 实际偏航（展开，避免绕回）
            yaws = unwrap([r["yaw"] for r in rec]) if rec else [s0["yaw"], s1["yaw"]]
            dyaw = yaws[-1] - yaws[0]
            # 理想偏航：由**实际**轮转角推算
            ideal = (R_WHEEL * dqR - R_WHEEL * dqL) / B_WHEEL
            dx = s1["x"] - s0["x"]
            dy = s1["y"] - s0["y"]
            vL_act = float(np.mean([r["vL"] for r in rec])) if rec else 0.0
            vR_act = float(np.mean([r["vR"] for r in rec])) if rec else 0.0
            zs = [r["z"] for r in rec] if rec else [s0["z"]]

            rec_out = {
                "run_id": f"{args.config}_{rep}_{cname}",
                "config_id": args.config,
                "command": cname,
                "physics_dt": dt,
                "duration": args.duration,
                "left_target": wl, "right_target": wr,
                "left_actual_mean": vL_act, "right_actual_mean": vR_act,
                "left_angle_delta": dqL, "right_angle_delta": dqR,
                "x_delta": dx, "y_delta": dy,
                "yaw_delta_deg": math.degrees(dyaw),
                "ideal_yaw_delta_deg": math.degrees(ideal),
                "yaw_vs_ideal_deg": math.degrees(dyaw - ideal),
                "body_height_min": min(zs), "body_height_max": max(zs),
                "no_contact": args.no_contact,
                "cmd_api": args.cmd_api,
            }
            trials.append(rec_out)

            print(f"\n[diag] --- {rec_out['run_id']} ---", flush=True)
            print(f"[diag]   目标轮速     L={wl:+.3f}  R={wr:+.3f} rad/s", flush=True)
            print(f"[diag]   实际轮速均值 L={vL_act:+.3f}  R={vR_act:+.3f} rad/s"
                  f"   （跟踪率 L={vL_act/wl*100 if wl else float('nan'):.1f}% "
                  f"R={vR_act/wr*100 if wr else float('nan'):.1f}%）", flush=True)
            print(f"[diag]   实际轮转角   ΔL={dqL:+.4f}  ΔR={dqR:+.4f} rad", flush=True)
            print(f"[diag]   实际偏航     {math.degrees(dyaw):+9.3f}°", flush=True)
            print(f"[diag]   理想偏航     {math.degrees(ideal):+9.3f}°"
                  f"   （由实际轮转角反算）", flush=True)
            print(f"[diag]   两者之差     {math.degrees(dyaw-ideal):+9.3f}°"
                  f"   ← 这个是轮地运动偏差", flush=True)
            print(f"[diag]   位移         Δx={dx:+.4f}  Δy={dy:+.4f}", flush=True)
            print(f"[diag]   车体高度     {min(zs):.4f} ~ {max(zs):.4f}", flush=True)

    # ---- 汇总 ----
    print("\n" + "=" * 78, flush=True)
    print(f"[diag] 汇总  config={args.config}  repeat={args.repeat}", flush=True)
    print(f"[diag] {'动作':<10}{'实际偏航':>11}{'理想偏航':>11}{'轮地偏差':>11}"
          f"{'L跟踪':>9}{'R跟踪':>9}", flush=True)
    for cname, wl, wr in COMMANDS:
        rows = [t for t in trials if t["command"] == cname]
        if not rows:
            continue
        ay = np.mean([t["yaw_delta_deg"] for t in rows])
        iy = np.mean([t["ideal_yaw_delta_deg"] for t in rows])
        yv = np.mean([t["yaw_vs_ideal_deg"] for t in rows])
        lt = np.mean([t["left_actual_mean"] / t["left_target"] * 100 for t in rows])
        rt = np.mean([t["right_actual_mean"] / t["right_target"] * 100 for t in rows])
        print(f"[diag] {cname:<10}{ay:>+10.3f}°{iy:>+10.3f}°{yv:>+10.3f}°"
              f"{lt:>8.1f}%{rt:>8.1f}%", flush=True)
    print("=" * 78, flush=True)

    outp = os.path.join(out_dir,
                        f"{args.config}_{time.strftime('%Y%m%d_%H%M%S')}.json")
    with open(outp, "w", encoding="utf-8") as f:
        json.dump({"config": args.config, "repeat": args.repeat,
                   "duration": args.duration, "physics_dt": dt,
                   "no_contact": args.no_contact,
                "cmd_api": args.cmd_api,
                   "r_wheel": R_WHEEL, "wheel_separation": B_WHEEL,
                   "mass_info": mass_info, "trials": trials},
                  f, ensure_ascii=False, indent=2, default=str)
    print(f"[diag] 结果 → {outp}", flush=True)

    app.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
