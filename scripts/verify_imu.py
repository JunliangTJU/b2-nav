#!/usr/bin/env python3
"""
IMU 验证（实施文档 §2.1 / §7.1）

核心目的：证明 IMU 能修正轮式里程计那 5.5% 的偏航尺度误差。
每条轨迹同时跑三个量并对比：
    真值（仿真位姿）  —— 基准
    轮式里程计        —— 线位移可靠，角位移有系统性偏差（实测 5.5%）
    IMU 陀螺积分      —— 角速度不受打滑影响，应显著更接近真值

用法：
    ~/isaacsim/python.sh scripts/verify_imu.py
    ~/isaacsim/python.sh scripts/verify_imu.py --noise   # 打开 IMU 噪声

输出：outputs/runs/imu/ 下的 JSON 与逐点轨迹。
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

GRAVITY = 9.81
failures = []


def log(m):
    print(f"[imu] {m}", flush=True)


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
    ap.add_argument("--noise", action="store_true", help="打开 IMU 噪声与零偏")
    ap.add_argument("--headless", action="store_true")
    args = ap.parse_args()

    out_dir = os.path.join(PROJECT_ROOT, "outputs", "runs", "imu")
    os.makedirs(out_dir, exist_ok=True)

    log("启动 Isaac Sim ...")
    from isaacsim.simulation_app import SimulationApp

    app = SimulationApp({"headless": args.headless})

    import omni.timeline
    from isaacsim.core.api import World

    from sim.imu import ImuIntegrator
    from sim.odometry import WheelOdometry
    from sim.robot_factory import RobotFactory
    from sim.sensor_setup import SensorRig

    world = World(stage_units_in_meters=1.0)
    RobotFactory.add_ground()
    bot = RobotFactory.load(world)
    world.reset()

    rig = SensorRig.attach(with_camera=False, with_lidar=False, with_imu=True,
                           sim_app=app, world=world)
    if rig.imu is None:
        bad("IMU 未能挂载")
        app.close()
        return 1

    omni.timeline.get_timeline_interface().play()
    dt = world.get_physics_dt()

    odom = WheelOdometry(bot)
    imu = ImuIntegrator(rig.imu, noise=args.noise)

    info(f"physics_dt = {dt:.6f} s")
    info(f"IMU 噪声：{'开' if args.noise else '关'}"
         f"（陀螺 σ={imu.cfg['noise']['gyro_std_dps']} °/s，"
         f"零偏 {imu.cfg['noise']['gyro_bias_dps']} °/s）")

    result = {"noise": bool(args.noise), "tests": {}}

    def truth():
        p, q = bot.art.get_world_pose()
        return float(p[0]), float(p[1]), euler_yaw(q)

    def prep():
        world.reset()
        bot.stop()
        for _ in range(90):
            world.step(render=False)
        tx, ty, tyaw = truth()
        odom.reset(tx, ty, tyaw)
        imu.reset(tyaw)
        return tx, ty, tyaw

    def run(v, omega, seconds):
        """并行跑里程计与 IMU，逐步记录三方对比。"""
        bot.drive(v, omega)
        n = int(round(seconds / dt))
        traj = []
        for i in range(n):
            world.step(render=False)
            odom.update(dt)
            imu.update(dt)
            if i % 30 == 0:
                tx, ty, tyaw = truth()
                traj.append({
                    "t": i * dt,
                    "truth_yaw_deg": math.degrees(tyaw),
                    "odom_yaw_deg": math.degrees(odom.yaw),
                    "imu_yaw_deg": math.degrees(imu.yaw),
                    "ang_vel_z_dps": math.degrees(float(imu.ang_vel[2])),
                })
        bot.stop()
        for _ in range(60):
            world.step(render=False)
            odom.update(dt)
            imu.update(dt)
        return traj

    # ============================================================ 1 静止
    print("\n" + "=" * 66)
    print("1. 静止（检验重力与零偏）")
    print("=" * 66, flush=True)
    prep()
    for _ in range(int(1.0 / dt)):
        world.step(render=False)
        imu.update(dt)
    acc = imu.lin_acc
    gv = imu.ang_vel
    acc_mag = float(np.linalg.norm(acc))
    info(f"线加速度 ({acc[0]:+.4f}, {acc[1]:+.4f}, {acc[2]:+.4f}) m/s²，"
         f"模长 {acc_mag:.4f}")
    info(f"角速度 ({gv[0]:+.5f}, {gv[1]:+.5f}, {gv[2]:+.5f}) rad/s")
    if abs(acc_mag - GRAVITY) < 0.5:
        ok(f"静止时加速度模长 {acc_mag:.4f} ≈ 重力 {GRAVITY} m/s²")
    else:
        bad(f"静止时加速度模长 {acc_mag:.4f} 偏离重力 {GRAVITY}")
    if abs(float(gv[2])) < math.radians(1.0):
        ok(f"静止时角速度 z 分量 {math.degrees(float(gv[2])):+.4f} °/s ≈ 0")
    else:
        bad(f"静止时角速度 z 分量 {math.degrees(float(gv[2])):+.4f} °/s 偏大")
    result["tests"]["static"] = {
        "acc": [float(x) for x in acc], "acc_mag": acc_mag,
        "ang_vel": [float(x) for x in gv]}

    # ============================================================ 2-4 三方对比
    def measure(v, omega, seconds):
        """跑一段轨迹，返回三方各自的起止偏航。"""
        st = (truth()[2], odom.yaw, imu.yaw)
        traj = run(v, omega, seconds)
        en = (truth()[2], odom.yaw, imu.yaw)
        return st, traj, en

    def report(label, st, traj, en, expect_sign=None):
        d_t = math.degrees(norm(en[0] - st[0]))
        d_o = math.degrees(norm(en[1] - st[1]))
        d_i = math.degrees(norm(en[2] - st[2]))
        e_o = abs(d_o - d_t)
        e_i = abs(d_i - d_t)
        info(f"真值转过   {d_t:+9.3f}°")
        info(f"轮式里程计 {d_o:+9.3f}°   误差 {e_o:6.3f}° ({100*e_o/max(abs(d_t),1e-6):5.1f}%)")
        info(f"IMU 陀螺   {d_i:+9.3f}°   误差 {e_i:6.3f}° ({100*e_i/max(abs(d_t),1e-6):5.1f}%)")
        if e_i < e_o:
            ok(f"IMU 明显优于轮式里程计：误差 {e_i:.3f}° < {e_o:.3f}°"
               f"（改善 {100*(1-e_i/max(e_o,1e-9)):.0f}%）")
            verdict = True
        else:
            bad(f"IMU 未优于轮式里程计：误差 {e_i:.3f}° ≥ {e_o:.3f}°")
            verdict = False
        return {"truth_deg": d_t, "odom_deg": d_o, "imu_deg": d_i,
                "odom_err_deg": e_o, "imu_err_deg": e_i,
                "imu_better": verdict, "traj": traj}

    print("\n" + "=" * 66)
    print("2. 原地旋转 —— 核心对比（IMU 能否修正偏航尺度误差）")
    print("=" * 66, flush=True)
    prep()
    st, traj, en = measure(0.0, 1.0, 3.0)
    result["tests"]["spin"] = report("spin", st, traj, en)

    print("\n" + "=" * 66)
    print("3. 圆弧（线速度与角速度同时非零）")
    print("=" * 66, flush=True)
    prep()
    st, traj, en = measure(0.20, 0.5, 6.0)
    result["tests"]["arc"] = report("arc", st, traj, en)

    print("\n" + "=" * 66)
    print("4. 多段路径（4 段直行 + 4 次 90° 转弯）")
    print("=" * 66, flush=True)
    prep()
    st = (truth()[2], odom.yaw, imu.yaw)
    all_traj = []
    for leg in range(4):
        t = run(0.25, 0.0, 4.0)
        all_traj += t
        # 闭环转弯：按真值偏航反馈到 90°
        y0 = truth()[2]
        bot.drive(0.0, 1.0)
        for _ in range(int(6.0 / dt)):
            world.step(render=False)
            odom.update(dt)
            imu.update(dt)
            if abs(math.degrees(norm(truth()[2] - y0))) >= 89.0:
                break
        bot.stop()
        for _ in range(60):
            world.step(render=False)
            odom.update(dt)
            imu.update(dt)
    en = (truth()[2], odom.yaw, imu.yaw)
    result["tests"]["multileg"] = report("multileg", st, all_traj, en)

    # ============================================================ 汇总
    print("\n" + "=" * 66)
    if failures:
        print(f"IMU 验证：❌ 失败 {len(failures)} 项")
        for f in failures:
            print(f"   - {f}")
    else:
        print("IMU 验证：✅ 全部通过")
    print("=" * 66, flush=True)

    result["failures"] = failures
    result["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
    p = os.path.join(out_dir, "verify_imu.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"[imu] 结果 → {p}", flush=True)

    app.close()
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
