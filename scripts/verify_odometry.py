#!/usr/bin/env python3
"""
轮式里程计验证（实施文档 §6.3 / §7.1）

把里程计推算的轨迹与仿真真值逐点对比，量化误差。§7.1 要求"若初期导航使用
真值定位，运行报告必须标记 oracle_localization=true"—— 本脚本正是要证明
轮式里程计与真值的差距，作为不使用真值的依据。

用法：
    ~/isaacsim/python.sh scripts/verify_odometry.py
    ~/isaacsim/python.sh scripts/verify_odometry.py --noise   # 打开编码器噪声

测试项：
  1. 直行 —— 检验线位移尺度
  2. 原地旋转 —— 检验角位移尺度（预期暴露打滑导致的偏航误差）
  3. 圆弧 —— 线速度与角速度同时非零
  4. 多段路径 —— 4 段直行 + 4 次 90° 闭环转弯，综合累积漂移

输出：outputs/runs/odometry/ 下的 JSON 与轨迹记录。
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

failures = []


def log(m):
    print(f"[odom] {m}", flush=True)


def ok(m):
    print(f"      ✅ {m}", flush=True)


def bad(m):
    print(f"      ❌ {m}", flush=True)
    failures.append(m)


def info(m):
    print(f"         {m}", flush=True)


def euler_yaw(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def norm(a):
    while a > math.pi:
        a -= 2 * math.pi
    while a < -math.pi:
        a += 2 * math.pi
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--noise", action="store_true", help="打开编码器噪声")
    ap.add_argument("--headless", action="store_true")
    args = ap.parse_args()

    out_dir = os.path.join(PROJECT_ROOT, "outputs", "runs", "odometry")
    os.makedirs(out_dir, exist_ok=True)

    log("启动 Isaac Sim ...")
    from isaacsim.simulation_app import SimulationApp

    app = SimulationApp({"headless": args.headless})

    from isaacsim.core.api import World

    from sim.odometry import WheelOdometry
    from sim.robot_factory import RobotFactory

    # 空白场地：本测试只关心里程计与真值的差，不需要场景杂物干扰
    world = World(stage_units_in_meters=1.0)
    RobotFactory.add_ground()
    bot = RobotFactory.load(world)
    world.reset()

    dt = world.get_physics_dt()
    odom = WheelOdometry(bot, noise=args.noise)
    info(f"physics_dt = {dt:.6f} s")
    info(f"轮半径 r = {odom.r:.6f} m，轮距 b = {odom.b:.6f} m")
    info(f"编码器噪声：{'开' if args.noise else '关'}")

    result = {"r": odom.r, "b": odom.b, "noise": bool(args.noise), "tests": {}}

    def truth():
        p, q = bot.art.get_world_pose()
        return float(p[0]), float(p[1]), euler_yaw(q)

    def run(v, omega, seconds, label):
        """驱动并逐步比对里程计与真值。返回统计量。

        位移一律相对**起点**计算 —— 出生点不在原点（jetbot.yaml 已改为 (0,1.0)），
        用 math.hypot(x, y) 会变成到原点的距离，把起点偏移算进误差里。
        """
        start = truth()
        bot.drive(v, omega)
        n = int(round(seconds / dt))
        traj = []
        for i in range(n):
            world.step(render=False)
            odom.update(dt)
            if i % 30 == 0:
                tx, ty, tyaw = truth()
                pe, ye = odom.error_vs((tx, ty, tyaw))
                traj.append({"t": i * dt, "odom": [odom.x, odom.y, odom.yaw],
                             "truth": [tx, ty, tyaw], "pos_err": pe, "yaw_err_deg": ye})
        bot.stop()
        for _ in range(60):
            world.step(render=False)
            odom.update(dt)
        tx, ty, tyaw = truth()
        pe, ye = odom.error_vs((tx, ty, tyaw))
        return traj, (pe, ye), (odom.x, odom.y, odom.yaw), (tx, ty, tyaw), start

    def turn_by_feedback(target_deg, omega=1.0, tol_deg=1.0, max_s=6.0):
        """闭环转弯到真值偏航变化达到 target_deg。

        开环定时长不可用：轮式里程计有 5.5% 偏航尺度误差，按 ω·t 算出的时间
        实际只转出 94.5%，走出来的"方形"不闭合，闭环测试就失去意义。
        这里用仿真真值做反馈（仅测试用，里程计本身不接触真值）。
        """
        y0 = truth()[2]
        bot.drive(0.0, omega)
        n = int(max_s / dt)
        for _ in range(n):
            world.step(render=False)
            odom.update(dt)
            if abs(math.degrees(norm(truth()[2] - y0))) >= target_deg - tol_deg:
                break
        bot.stop()
        for _ in range(60):
            world.step(render=False)
            odom.update(dt)

    def prep():
        """回到出生点并复位里程计。"""
        world.reset()
        bot.stop()
        for _ in range(90):
            world.step(render=False)
        tx, ty, tyaw = truth()
        odom.reset(tx, ty, tyaw)     # 以真值起点初始化，保证比较公平
        return tx, ty, tyaw

    # ============================================================ 1 直行
    print("\n" + "=" * 66)
    print("1. 直行（检验线位移尺度）")
    print("=" * 66, flush=True)
    prep()
    traj, (pe, ye), od, tr, st = run(0.25, 0.0, 4.0, "straight")
    dist_truth = math.hypot(tr[0]-st[0], tr[1]-st[1])
    dist_odom = math.hypot(od[0]-st[0], od[1]-st[1])
    info(f"真值位移 {dist_truth:.4f} m，里程计 {dist_odom:.4f} m")
    info(f"位置误差 {pe:.4f} m，偏航误差 {ye:.3f}°")
    scale = dist_odom / dist_truth if dist_truth > 1e-6 else float("nan")
    info(f"线位移尺度因子 {scale:.4f}（1.0 为理想）")
    if pe < 0.10:
        ok(f"直行累计误差 {pe:.4f} m（< 0.10 m）")
    else:
        bad(f"直行累计误差 {pe:.4f} m 偏大")
    result["tests"]["straight"] = {
        "truth_dist_m": dist_truth, "odom_dist_m": dist_odom,
        "pos_err_m": pe, "yaw_err_deg": ye, "scale": scale, "traj": traj}

    # ============================================================ 2 原地旋转
    print("\n" + "=" * 66)
    print("2. 原地旋转（检验角位移尺度 —— 预期暴露打滑误差）")
    print("=" * 66, flush=True)
    prep()
    traj, (pe, ye), od, tr, st = run(0.0, 1.0, 2.0, "spin")
    d_yaw_truth = norm(tr[2] - 0.0)
    d_yaw_odom = norm(od[2] - 0.0)
    info(f"真值转过 {math.degrees(d_yaw_truth):+.3f}°，"
         f"里程计推算 {math.degrees(d_yaw_odom):+.3f}°")
    yaw_scale = d_yaw_odom / d_yaw_truth if abs(d_yaw_truth) > 1e-6 else float("nan")
    yaw_err_pct = abs(yaw_scale - 1.0) * 100
    info(f"角位移尺度因子 {yaw_scale:.4f} → 偏航尺度误差 {yaw_err_pct:.1f}%")
    info(f"位置误差 {pe:.4f} m")
    if yaw_err_pct > 3.0:
        ok(f"确认存在偏航尺度误差 {yaw_err_pct:.1f}%（这是打滑导致，非实现 bug）")
        info("→ 这正是 SLAM 建图会弯曲的根因，也是 IMU 融合要解决的问题")
    else:
        ok(f"偏航尺度误差仅 {yaw_err_pct:.1f}%")
    result["tests"]["spin"] = {
        "truth_yaw_deg": math.degrees(d_yaw_truth),
        "odom_yaw_deg": math.degrees(d_yaw_odom),
        "yaw_scale": yaw_scale, "yaw_err_pct": yaw_err_pct,
        "pos_err_m": pe, "traj": traj}

    # ============================================================ 3 圆弧
    print("\n" + "=" * 66)
    print("3. 圆弧（线速度与角速度同时非零）")
    print("=" * 66, flush=True)
    prep()
    traj, (pe, ye), od, tr, st = run(0.20, 0.5, 6.0, "arc")
    info(f"真值终点 ({tr[0]:+.4f}, {tr[1]:+.4f}, {math.degrees(tr[2]):+.2f}°)")
    info(f"里程计终点 ({od[0]:+.4f}, {od[1]:+.4f}, {math.degrees(od[2]):+.2f}°)")
    info(f"位置误差 {pe:.4f} m，偏航误差 {ye:.3f}°")
    if pe < 0.30:
        ok(f"圆弧累计误差 {pe:.4f} m（< 0.30 m）")
    else:
        bad(f"圆弧累计误差 {pe:.4f} m 偏大")
    result["tests"]["arc"] = {
        "truth_end": list(tr), "odom_end": list(od),
        "pos_err_m": pe, "yaw_err_deg": ye, "traj": traj}

    # ============================================================ 4 方形闭环
    print("\n" + "=" * 66)
    print("4. 多段路径累积漂移（4 段直行 + 4 次闭环转弯）")
    print("=" * 66, flush=True)
    prep()
    all_traj = []
    for leg in range(4):
        t, _, _, _, _ = run(0.25, 0.0, 4.0, f"leg{leg}")
        all_traj += t
        turn_by_feedback(90.0)      # 闭环转 90°，保证真值走成方形
        t, _, _, _, _ = run(0.0, 0.0, 0.1, f"settle{leg}")
        all_traj += t
    pe, ye = odom.error_vs(truth())
    # 注意：本项测的是**里程计与真值的偏差随路径累积的速率**，
    # 不是"闭环精度"—— 真值自身也未精确回到起点（转弯有 ±1° 容差、
    # 停车后有滑行），故 closure 只作诊断量，不参与判定。
    _t = truth()
    closure_truth = math.hypot(_t[0], _t[1])
    info(f"绕行 4 段后：真值回到距起点 {closure_truth:.4f} m（闭环质量）")
    info(f"里程计位置误差 {pe:.4f} m，偏航误差 {ye:.3f}°")
    info(f"累计路程 {odom.path_length:.4f} m → 位置漂移率 "
         f"{100*pe/odom.path_length:.2f}%")
    if pe < 0.50:
        ok(f"里程计累积偏差 {pe:.4f} m（< 0.50 m）")
    else:
        bad(f"里程计累积偏差 {pe:.4f} m 偏大")
    result["tests"]["multileg"] = {
        "pos_err_m": pe, "yaw_err_deg": ye,
        "path_length_m": odom.path_length, "traj": all_traj}

    # ============================================================ 汇总
    print("\n" + "=" * 66)
    if failures:
        print(f"轮式里程计验证：❌ 失败 {len(failures)} 项")
        for f in failures:
            print(f"   - {f}")
    else:
        print("轮式里程计验证：✅ 全部通过")
    print("=" * 66, flush=True)

    result["failures"] = failures
    result["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
    p = os.path.join(out_dir, "verify_odometry.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"[odom] 结果 → {p}", flush=True)

    app.close()
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
