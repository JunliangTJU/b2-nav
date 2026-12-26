#!/usr/bin/env python3
"""
动态障碍验证（实施文档 §5.4）

用法：
    ~/isaacsim/python.sh scripts/verify_dynamic_obstacle.py
    ~/isaacsim/python.sh scripts/verify_dynamic_obstacle.py --scene warehouse_nav
    ~/isaacsim/python.sh scripts/verify_dynamic_obstacle.py --behavior crossing

验证四项：
  1. **运动学正确** —— 位姿是时间的纯函数，逐段核对位置与速度
  2. **激光可见**   —— 障碍物在机器人正前方时，激光测距与几何一致
  3. **能挡住机器人** —— 机器人朝障碍物直行，应在其前停下而非穿过
  4. **按轨迹往复** —— 跑满一个周期，确认回到起点（循环行为）

为什么这四项而不是"看起来能动就行"：
    §5.4 明确要求"按固定路径运动不等于具备自主避障"。
    障碍物本身只是激励源，真正要考察的是机器人侧的反应。
    所以必须证明障碍物**确实可被感知、确实会造成阻挡**，
    否则后面测"机器人如何应对"时，测到的是一个它根本没看见的东西。

输出：
    outputs/runs/dynamic_obstacle/<tag>.json
    outputs/runs/dynamic_obstacle/<tag>_traj.png
"""

import argparse
import json
import math
import os
import sys

import numpy as np

PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
sys.path.insert(0, PROJECT_ROOT)

CFG_PATH = os.path.join(PROJECT_ROOT, "configs/scenes/warehouse_nav.yaml")


def norm(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def load_cfg(path):
    import yaml
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="warehouse_nav")
    ap.add_argument("--behavior", default=None,
                    help="只测某一种行为（crossing/oncoming/slow_ahead）")
    ap.add_argument("--tag", default="dynamic_obstacle")
    ap.add_argument("--periods", type=float, default=1.2,
                    help="运动学验证跑多少个周期")
    args = ap.parse_args()

    cfg = load_cfg(CFG_PATH)
    sc = cfg["scene"]
    obstacles_cfg = cfg["dynamic_obstacles"]
    if args.behavior:
        obstacles_cfg = [o for o in obstacles_cfg
                         if o.get("behavior") == args.behavior]
        if not obstacles_cfg:
            print(f"❌ 没有 behavior={args.behavior} 的障碍配置", flush=True)
            return 2

    runs_dir = os.path.join(PROJECT_ROOT, "outputs/runs/dynamic_obstacle")
    os.makedirs(runs_dir, exist_ok=True)

    from isaacsim.simulation_app import SimulationApp

    app = SimulationApp({"headless": False})   # 激光要窗口

    import omni.timeline
    import yaml
    from isaacsim.core.api import World
    from isaacsim.core.utils.stage import add_reference_to_stage

    from sim.dynamic_obstacle import KinematicObstacle
    from sim.robot_factory import RobotFactory
    from sim.sensor_setup import SensorRig

    with open(os.path.join(PROJECT_ROOT, "configs/runtime_manifest.yaml"),
              encoding="utf-8") as f:
        mf = yaml.safe_load(f)
    root = mf["simulation"]["asset_root"]
    scene = mf["assets"]["scenes"][args.scene]

    print(f"[dyn] 加载场景 {args.scene} ...", flush=True)
    world = World(stage_units_in_meters=1.0)
    add_reference_to_stage(usd_path=root + scene["path"],
                           prim_path="/World/Environment")

    # 出生点取配置里的实测净空点（仓库原点在货架里，不能用默认值）
    bot = RobotFactory.load(world, spawn_translate=sc["spawn"])
    world.reset()
    rig = SensorRig.attach(with_camera=False, with_lidar=True, with_imu=False,
                           sim_app=app, world=world)
    omni.timeline.get_timeline_interface().play()
    print("[dyn] 预热 ...", flush=True)
    rig.update(steps=260, sim_app=app)

    rp, _ = bot.art.get_world_pose()
    spawn = np.array([float(rp[0]), float(rp[1]), float(rp[2])])
    print(f"[dyn] 机器人落稳于 {np.round(spawn,3)}", flush=True)

    obs_list = []
    for i, oc in enumerate(obstacles_cfg):
        ob = KinematicObstacle(
            prim_path=f"/World/DynamicObstacles/obs_{i}",
            size=oc["size"], waypoints=oc["waypoints"],
            speed_mps=oc["speed_mps"], floor_z=sc["floor_z"],
            dwell_s=oc.get("dwell_s", 0.0),
            initial_delay_s=oc.get("initial_delay_s", 0.0),
            loop=oc.get("loop", True), color=tuple(oc.get("color", (0.9, 0.35, 0.1))),
        )
        print(f"\n[dyn] {ob.describe()}", flush=True)
        obs_list.append((ob, oc))

    results = {"scene": args.scene, "checks": [], "obstacles": []}

    # ================================================================ 1 运动学
    print("\n[dyn] ==== 1. 运动学：位姿是时间的纯函数 ====", flush=True)
    kin_ok = True
    for ob, oc in obs_list:
        T = ob.total_T * args.periods
        ts = np.arange(0.0, T, 0.1)
        poses = np.array([ob.pose_at(t) for t in ts])
        # 速度核对：相邻采样点的位移 / 时间间隔，应等于设定速度（停留段除外）
        d = np.hypot(np.diff(poses[:, 0]), np.diff(poses[:, 1]))
        v = d / 0.1
        moving = v[v > 1e-6]
        v_mean = float(moving.mean()) if len(moving) else 0.0
        v_err = abs(v_mean - oc["speed_mps"]) / oc["speed_mps"]
        # 同一 t 查两次必须完全一致（纯函数）
        replay = np.array([ob.pose_at(t) for t in ts])
        deterministic = bool(np.allclose(poses, replay))
        # 循环：一个周期**结束前**应回到起点附近。
        # ⚠️ 不能查 pose_at(total_T)：循环模式下那里会先取模成 0，
        # 结果恒等于起点，这项判据就永远通过、等于没测。
        p0 = np.array(ob.pose_at(0.0)[:2])
        pT = np.array(ob.pose_at(max(0.0, ob.total_T - 0.02))[:2])
        loop_err = float(np.linalg.norm(pT - p0))
        ok = v_err < 0.02 and deterministic and (loop_err < 0.02 or not oc.get("loop", True))
        kin_ok &= ok
        print(f"[dyn]   {oc.get('behavior','?')}: 设定速度 {oc['speed_mps']:.3f} m/s，"
              f"实测 {v_mean:.3f} m/s（误差 {v_err*100:.1f}%），"
              f"可复现={deterministic}，周期回起点误差 {loop_err:.4f} m → "
              f"{'✅' if ok else '❌'}", flush=True)
        results["obstacles"].append({
            "behavior": oc.get("behavior"), "prim": ob.prim_path,
            "speed_set": oc["speed_mps"], "speed_measured": v_mean,
            "deterministic": deterministic, "loop_err_m": loop_err, "ok": ok})
    results["checks"].append({"name": "kinematics", "ok": bool(kin_ok)})

    # ================================================================ 2 激光可见
    #
    # ⚠️ 不移动机器人再测。激光是 360° 的，在出生点就能看到障碍物；
    # 而之前用 set_world_pose 挪机器人之后激光反而拿不到数据。
    # 直接在出生位姿上按方位角找回波，更稳也更省事。
    ob0, oc0 = obs_list[0]          # 后续几项都针对第一个障碍物
    print("\n[dyn] ==== 2. 激光可见性 ====", flush=True)
    # 先确认障碍物**真的**在配置的坐标上（读回包围盒，不信"设置成功"）
    _mc = ob0.measured_center()
    _want = np.array([oc0["waypoints"][0][0], oc0["waypoints"][0][1],
                      sc["floor_z"] + ob0.size[2] / 2.0])
    print(f"[dyn]   障碍物实测中心 {np.round(_mc,3)}，期望 {np.round(_want,3)}，"
          f"偏差 {np.linalg.norm(_mc-_want):.3f} m", flush=True)
    lidar_ok = False
    ob0.update(0.0)                      # 固定在第一个航点
    for _ in range(40):
        world.step(render=False)
    rig.update(steps=40, sim_app=app)

    rp0, _ = bot.art.get_world_pose()
    rx, ry = float(rp0[0]), float(rp0[1])
    oc_xy = np.array(oc0["waypoints"][0])

    # 从机器人指向障碍物中心的方向，换算成激光方位角。
    # 激光方位角 0 = 机器人 +X，逆时针为正（与 ROS LaserScan 一致）。
    _, rq = bot.art.get_world_pose()
    yaw0 = math.atan2(2 * (float(rq[0]) * float(rq[3]) + float(rq[1]) * float(rq[2])),
                      1 - 2 * (float(rq[2]) ** 2 + float(rq[3]) ** 2))
    vec = oc_xy - np.array([rx, ry])
    dist_c = float(np.linalg.norm(vec))
    world_ang = math.atan2(vec[1], vec[0])
    az_target = norm(world_ang - yaw0)

    # ⚠️ 必须**跨帧累积一整圈**再查。
    # 旋转激光单帧只含约 60°（10 Hz 转一圈，一帧约 1/6 圈），
    # 直接看当前帧的话，目标方位很可能不在这一帧里 ——
    # 实测障碍物在 +116.6°，而单帧只覆盖一段，于是在 527 个点里
    # "找不到回波"，误判成看不见。
    # verify_sensors.py 一直是这么做的（累积 40 轮），这里对齐。
    acc = {}
    frames_used = 0
    for _ in range(40):
        rig.update(steps=2, sim_app=app)
        f = rig.get_scan()
        rr = f.get("range") if f else None
        aa = f.get("azimuth") if f else None
        if rr is None or aa is None or not len(rr):
            continue
        frames_used += 1
        for a, d in zip(np.asarray(aa, dtype=np.float64).reshape(-1),
                        np.asarray(rr, dtype=np.float64).reshape(-1)):
            k = int(round(math.degrees(a) * 2)) % 720
            if k not in acc or d < acc[k]:
                acc[k] = float(d)

    if not acc:
        print("[dyn]   ❌ 累积后仍无激光数据", flush=True)
    else:
        keys = np.array(sorted(acc), dtype=np.float64)
        vals = np.array([acc[k] for k in keys], dtype=np.float64)
        az_all = np.radians(keys / 2.0)
        da = np.abs((az_all - az_target + np.pi) % (2 * np.pi) - np.pi)
        sel = (da < math.radians(6)) & np.isfinite(vals) & (vals > 0.05)
        expect = dist_c - max(ob0.size[0], ob0.size[1]) / 2.0
        print(f"[dyn]   累积 {frames_used} 帧，覆盖 {len(acc)} 个方位角分箱",
              flush=True)
        if sel.sum() == 0:
            print(f"[dyn]   ❌ 方位 {math.degrees(az_target):+.1f}° 附近无有效回波",
                  flush=True)
        else:
            d_meas = float(np.median(vals[sel]))
            err = abs(d_meas - expect)
            lidar_ok = err < 0.30
            print(f"[dyn]   机器人 ({rx:+.2f},{ry:+.2f}) → 障碍物中心 "
                  f"{dist_c:.2f} m，方位 {math.degrees(az_target):+.1f}°", flush=True)
            print(f"[dyn]   预期前表面 {expect:.2f} m，激光实测 {d_meas:.3f} m，"
                  f"误差 {err:.3f} m（{int(sel.sum())} 个回波）→ "
                  f"{'✅ 能看到' if lidar_ok else '❌ 对不上'}", flush=True)
            results["lidar"] = {"expected_m": expect, "measured_m": d_meas,
                                "err_m": err, "n_rays": int(sel.sum()),
                                "ok": bool(lidar_ok)}
    results["checks"].append({"name": "lidar_sees_obstacle", "ok": bool(lidar_ok)})

    # ================================================================ 3 阻挡
    print("\n[dyn] ==== 3. 机器人直行撞向静止障碍物 ====", flush=True)
    # 障碍物固定在第一个航点，机器人从 d0 处朝它开
    block_ok = False
    wp0 = np.array(oc0["waypoints"][0])      # 障碍物固定在第一个航点
    d_start = 1.8
    rp2, _ = bot.art.get_world_pose()
    # ⚠️ 机器人放在障碍物的 +x 侧，必须朝 **-x** 才会撞上去。
    # 朝 +x 是背离障碍物，会一路开走，测出来"没被挡住"是假失败。
    bot.art.set_world_pose(
        position=np.array([wp0[0] + d_start, wp0[1], float(rp2[2])]),
        orientation=np.array([0.0, 0, 0, 1.0]))     # yaw=π，朝 -x
    for _ in range(80):
        world.step(render=False)
    rig.update(steps=80, sim_app=app)

    t = 0.0
    dt = world.get_physics_dt()
    min_gap = 1e9
    approach = []          # 机器人逼近轨迹，用于出图
    while t < 12.0:
        bot.drive(0.22, 0.0)                 # 直冲
        for _ in range(2):
            world.step(render=False)
            t += dt
        rig.update(steps=1, sim_app=app)
        rp3, _ = bot.art.get_world_pose()
        # 机器人在障碍物 +x 侧、朝 -x 驶来，间隙 = 机器人 x - 障碍物表面 x
        gap = float(rp3[0]) - float(wp0[0]) - ob0.size[0] / 2.0
        min_gap = min(min_gap, gap)
        approach.append((float(rp3[0]), float(rp3[1])))
    bot.stop()
    for _ in range(30):
        world.step(render=False)
        rig.update(steps=1, sim_app=app)
    rp4, _ = bot.art.get_world_pose()
    # 机器人不穿模：最小间隙应 ≥ -0.05 m（允许一点点穿插容差）
    # ⚠️ 判据必须同时满足两条，否则"根本没靠近"也会被算成通过：
    #   1) 真的靠近过（最小间隙 < 0.35 m）
    #   2) 没有穿透（最小间隙 > -0.06 m）
    approached = min_gap < 0.35
    no_penetration = min_gap > -0.06
    block_ok = approached and no_penetration
    print(f"[dyn]   12 秒直冲后，机器人前缘与障碍物表面最小间隙 "
          f"{min_gap:+.3f} m（靠近过={approached}，未穿透={no_penetration}）",
          flush=True)
    print(f"[dyn]   终点 x={float(rp4[0]):+.3f}（障碍物中心 x={wp0[0]:+.3f}）→ "
          f"{'✅ 被挡住，未穿过' if block_ok else '❌ 穿过去了'}", flush=True)
    results["blocking"] = {"min_gap_m": min_gap, "ok": bool(block_ok)}
    results["checks"].append({"name": "blocks_robot", "ok": bool(block_ok)})

    # ================================================================ 汇总
    print("\n[dyn] ==== 汇总 ====", flush=True)
    all_ok = True
    for c in results["checks"]:
        print(f"[dyn]   {c['name']:<24} {'✅' if c['ok'] else '❌'}", flush=True)
        all_ok &= c["ok"]
    print(f"[dyn] {'✅ 全部通过' if all_ok else '❌ 有未通过项'}", flush=True)

    results["ok"] = bool(all_ok)

    # ------------------------------------------------------------ 出图
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager

        CJK = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
        if os.path.isfile(CJK):
            font_manager.fontManager.addfont(CJK)
            plt.rcParams["font.family"] = \
                font_manager.FontProperties(fname=CJK).get_name()
        C_OBS = "#eb6834"     # 分类槽 2
        C_BOT = "#2a78d6"     # 分类槽 1
        plt.rcParams.update({"figure.facecolor": "#fcfcfb",
                             "axes.facecolor": "#fcfcfb",
                             "savefig.facecolor": "#fcfcfb",
                             "axes.edgecolor": "#c3c2b7",
                             "xtick.color": "#898781",
                             "ytick.color": "#898781",
                             "font.size": 10, "figure.dpi": 150,
                             "savefig.dpi": 150})

        fig, ax = plt.subplots(figsize=(7.2, 5.4))
        # 障碍物一个周期的轨迹
        ts = np.arange(0.0, ob0.total_T, 0.05)
        ps = np.array([ob0.pose_at(t) for t in ts])
        ax.plot(ps[:, 0], ps[:, 1], color=C_OBS, lw=2.0,
                label=f"障碍物轨迹（{oc0.get('behavior')}，"
                      f"{oc0['speed_mps']} m/s）")
        wps = np.array(oc0["waypoints"])
        ax.scatter(wps[:, 0], wps[:, 1], s=90, marker="*", color=C_OBS,
                   edgecolor="#fcfcfb", linewidth=1.5, zorder=5,
                   label="航点")
        # 机器人逼近轨迹
        if approach:
            ap = np.array(approach)
            ax.plot(ap[:, 0], ap[:, 1], color=C_BOT, lw=2.0,
                    label="机器人逼近轨迹")
            ax.scatter([ap[0, 0]], [ap[0, 1]], s=80, facecolor="none",
                       edgecolor=C_BOT, linewidth=2, zorder=5, label="机器人起点")
            ax.scatter([ap[-1, 0]], [ap[-1, 1]], s=70, marker="s",
                       color=C_BOT, zorder=5, label="停止位置")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        # 轨迹几乎是沿 x 的一条线，equal aspect 会把纵轴压成 0 ——
        # 给定一个有意义的 y 范围再看比例
        y_mid = float(np.mean([p[1] for p in oc0["waypoints"]]))
        ax.set_ylim(y_mid - 3.0, y_mid + 3.0)
        ax.set_aspect("equal")
        ax.grid(True, color="#e1e0d9", lw=0.7)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(frameon=False, fontsize=9, loc="best")
        ax.set_title("动态障碍：轨迹与机器人逼近（仓库场景）", pad=10)
        fig.tight_layout()
        png = os.path.join(runs_dir, f"{args.tag}_traj.png")
        fig.savefig(png, bbox_inches="tight")
        plt.close(fig)
        print(f"[dyn] 轨迹图 → {png}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[dyn] ⚠️ 出图失败（不影响结果）: {e}", flush=True)

    out = os.path.join(runs_dir, f"{args.tag}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print(f"[dyn] 结果 → {out}", flush=True)

    app.close()
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
