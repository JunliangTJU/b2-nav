#!/usr/bin/env python3
"""
传感器验证（实施文档 §6.3 / §12.1）

用法：
    scripts/isaac_python.sh scripts/verify_sensors.py
    scripts/isaac_python.sh scripts/verify_sensors.py --no-save

    scripts/isaac_python.sh scripts/verify_sensors.py --headless --no-save

无窗口测试使用独立的相机和 RTX 激光渲染产品。保留默认视口对象，
不调用可能使激光停止更新的 rep.orchestrator.step()。

验证内容：
  - RGB：分辨率、dtype、是否有实际图像内容
  - 深度：单位（米）、与场景几何的一致性（把测试物投影到像素再采样）
  - 激光：全周覆盖、与已知距离测试物的一致性、是否自遮挡
  - 深度与激光交叉印证

§12.1 第 5 条要求"放置已知距离测试物，激光量测与场景几何在预定容差内一致"。

输出：outputs/runs/sensors/ 下的 RGB 图、深度可视化与 JSON 结果。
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

TEST_BOX_DISTANCE_M = 2.0      # 测试物中心距车体原点的水平距离
TEST_BOX_SIZE_M = 0.5
TEST_BOX_CENTER_Z = 0.15
TOLERANCE_M = 0.15             # §12.1 要求容差与配置一起记录
SPINUP_FRAMES = 250            # 激光旋转扫描需要足够的仿真时间才稳定
ACCUM_FRAMES = 40              # 跨帧累积扫描的轮数

failures = []
notes = []


def project_to_pixel(rig, world_point):
    """世界点 → 像素，用 SensorRig 的投影模型。

    走过的弯路（三个坑，按踩到的顺序）：

    1) 按 configs/sensors/camera.yaml 写的 focal=0.75 手写投影公式。
       USD 的 focalLength 以场景单位的 1/10 计，直接写 prim 差 10 倍，
       相机实际用 0.075 —— 约 36 px 系统偏差。因偏差与位姿设置方法无关，
       一度被误判成安装角问题，还据此做了抬升与俯仰扫描，方向整个是错的。

    2) 改用 camera.get_image_coords_from_world_points()。
       它收的是**世界坐标**（内部乘 view 矩阵），传相机坐标不报错、
       静默给出 187 px 偏差；而且它用的 view 矩阵本身就不可用
       （见下）。已弃用。

    3) 用 FixedCuboid 当标尺推出"类报 fx 偏小 2.222 倍"，
       把 2.222 写进了配置和投影代码 —— **这个结论是错的**。
       FixedCuboid 的包围盒尺寸与渲染尺寸不一致（包围盒 0.25 m、
       渲染约 0.49 m），标尺本身就错了 2 倍。
       改用球体 + 自发光材质复测：类报 fx=229.06、
       横向差分实测 237.5、球直径实测 233，**类报内参没问题**。

    真正的原因是**位姿**：camera.get_view_matrix_ros() 取自 prim 的 xform，
    而 set_local_pose(camera_axes="world") 写进 prim 的朝向与渲染实际光轴
    差约 90° 偏航（prim 的 -Z 读出来朝机器人右侧，而画面明明朝正前方）。
    现由 SensorRig.get_camera_pose() 按配置安装参数构造位姿，
    实测残差 9.9 px。
    """
    uv = rig.project_world_to_image(np.asarray(world_point, dtype=np.float64).reshape(1, 3))
    return int(round(float(uv[0][0]))), int(round(float(uv[0][1])))


def log(m):
    print(f"[verify] {m}", flush=True)


def ok(m):
    print(f"      ✅ {m}", flush=True)


def bad(m):
    print(f"      ❌ {m}", flush=True)
    failures.append(m)


def info(m):
    print(f"         {m}", flush=True)


def note(m):
    """提示项：记录但不判失败。"""
    print(f"      ⚠️  {m}", flush=True)
    notes.append(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--headless", action="store_true", help="在无窗口模式下验证全部传感器")
    ap.add_argument("--no-save", action="store_true", help="不保存图像与结果")
    ap.add_argument("--steps", type=int, default=SPINUP_FRAMES,
                    help="采集前推进的帧数（激光旋转扫描需足够仿真时间才稳定）")
    args = ap.parse_args()

    out_dir = os.path.join(PROJECT_ROOT, "outputs", "runs", "sensors")
    if not args.no_save:
        os.makedirs(out_dir, exist_ok=True)

    import yaml

    with open(os.path.join(PROJECT_ROOT, "configs", "runtime_manifest.yaml"),
              encoding="utf-8") as f:
        manifest = yaml.safe_load(f)
    asset_root = manifest["simulation"]["asset_root"]
    robot_usd = asset_root + manifest["assets"]["robots"]["jetbot"]["path"]
    scene_usd = asset_root + manifest["assets"]["scenes"]["room_debug"]["path"]

    log("启动 Isaac Sim（无窗口）..." if args.headless else "启动 Isaac Sim（带窗口）...")
    from isaacsim.simulation_app import SimulationApp

    from sim.offscreen import simulation_config, suspend_viewport
    app = SimulationApp(simulation_config(args.headless))
    if args.headless:
        suspend_viewport()

    import omni.timeline
    from isaacsim.core.api import World
    from isaacsim.core.api.objects import FixedCuboid
    from isaacsim.core.utils.stage import add_reference_to_stage

    from sim.robot_factory import RobotFactory
    from sim.sensor_setup import SensorRig

    world = World(stage_units_in_meters=1.0)
    add_reference_to_stage(usd_path=scene_usd, prim_path="/World/Environment")
    bot = RobotFactory.load(world)

    # 用静态箱体（§5.3：箱体属于静态障碍）。
    # 不用 DynamicCuboid：受重力的箱子若出生时底部嵌入地面，会被物理求解器
    # 弹开甚至穿透地板（实测掉到 z≈-0.5），测试物就消失了。
    # ⚠️ 测试物必须相对**机器人实际出生点**摆放。出生点已改为 (0, 1.0)
    #（jetbot.yaml 中避开原点处桌子的净空点），若仍按世界原点摆，
    # 物体会落在机器人侧方而非正前方（实测偏 1 m）。
    world.reset()


    log("装配传感器 ...")
    def _zl(tag):
        import omni.usd as _o
        from pxr import UsdGeom as _G
        p = _o.get_context().get_stage().GetPrimAtPath("/World/Robot/base_link")
        t = _G.XformCache().GetLocalToWorldTransform(p).ExtractTranslation()
        print(f"[verify] z@ {tag}: base_link=({t[0]:+.3f},{t[1]:+.3f},{t[2]:+.3f})", flush=True)

    _zl("RobotFactory.load 后")
    rig = SensorRig.attach(sim_app=app, world=world)
    _zl("SensorRig.attach 后")

    # 旋转扫描式激光必须让时间线跑起来才会产生扫描帧
    omni_tl = omni.timeline.get_timeline_interface()
    omni_tl.play()

    _zl("预热前")
    log(f"推进仿真与渲染 {args.steps} 帧（激光预热）...")
    rig.update(steps=args.steps, sim_app=app)

    # 测试物必须在机器人**落稳之后**再放：出生点 z=0.05，而 Simple Room 的
    # 地板在 z=-0.7696，机器人会先下落 0.82 m。若按出生高度摆测试物，
    # 机器人落下去后测试物会悬在半空（实测差 0.82 m，激光与相机都看不到）。
    _rp, _rq = bot.art.get_world_pose()
    BOX_X = float(_rp[0]) + TEST_BOX_DISTANCE_M
    BOX_Y = float(_rp[1])
    BOX_Z = float(_rp[2]) + TEST_BOX_CENTER_Z
    print(f"[verify] 机器人落稳高度 z={float(_rp[2]):+.4f}，"
          f"测试物置于 ({BOX_X:+.3f}, {BOX_Y:+.3f}, {BOX_Z:+.3f})", flush=True)
    from isaacsim.core.api.objects import FixedCuboid as _FC
    _FC(prim_path="/World/TestBox",
        position=np.array([BOX_X, BOX_Y, BOX_Z]),
        scale=np.array([TEST_BOX_SIZE_M] * 3),
        color=np.array([1.0, 0.0, 0.0]))
    # 让渲染与物理看到新物体
    for _ in range(30):
        world.step(render=False)
    rig.update(steps=20, sim_app=app)
    _zl("预热后")

    # 从实测包围盒反推几何期望值，避免依赖 scale 参数的语义假设
    from pxr import Usd, UsdGeom

    _st = omni.usd.get_context().get_stage()
    _bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    _rng = _bc.ComputeWorldBound(_st.GetPrimAtPath("/World/TestBox")).ComputeAlignedRange()
    BOX_MIN = np.array(_rng.GetMin())
    BOX_MAX = np.array(_rng.GetMax())
    BOX_SIZE = BOX_MAX - BOX_MIN
    print(f"[verify] 测试箱实测包围盒 min={np.round(BOX_MIN,3)} max={np.round(BOX_MAX,3)}",
          flush=True)
    print(f"[verify] 实测尺寸 {np.round(BOX_SIZE,3)}", flush=True)
    # Simple Room 的地面低于世界原点，以落稳后的机器人基座高度为参照。
    if BOX_MIN[2] < float(_rp[2]) - 0.01:
        print(f"[verify] ⚠️  测试箱底部低于地面 ({BOX_MIN[2]:.3f})，可能已穿透", flush=True)

    result = {
        "test_box_bbox_min": [float(v) for v in BOX_MIN],
        "test_box_bbox_max": [float(v) for v in BOX_MAX],
        "test_box_distance_m": TEST_BOX_DISTANCE_M,
        "test_box_size_m": TEST_BOX_SIZE_M,
        "tolerance_m": TOLERANCE_M,
        "spinup_frames": args.steps,
    }

    # ============================================================ RGB
    print("\n" + "=" * 66)
    print("RGB 相机")
    print("=" * 66, flush=True)
    rgb = rig.get_rgb()
    if rgb is None or not rgb.size:
        bad("RGB 无数据")
    else:
        cfg_res = rig.cfg_camera["camera"]["resolution"]
        info(f"分辨率 {rgb.shape[1]}×{rgb.shape[0]}  dtype={rgb.dtype}")
        if [rgb.shape[1], rgb.shape[0]] != list(cfg_res):
            bad(f"分辨率与配置不符：{rgb.shape[1]}×{rgb.shape[0]} vs {cfg_res}")
        elif rgb.dtype != np.uint8:
            bad(f"dtype 应为 uint8，实际 {rgb.dtype}")
        else:
            ok("分辨率与 dtype 符合配置")

        uniq = len(np.unique(rgb.reshape(-1, rgb.shape[-1]), axis=0))
        info(f"不同颜色数 {uniq}")
        if uniq < 10:
            bad(f"图像内容过于单一（{uniq} 种颜色），可能对着虚空")
        else:
            ok(f"图像有实际内容（{uniq} 种颜色）")
        result["rgb"] = {"shape": list(rgb.shape), "unique_colors": int(uniq)}

        if not args.no_save:
            try:
                from PIL import Image

                p = os.path.join(out_dir, "rgb.png")
                Image.fromarray(rgb).save(p)
                info(f"已存图 → {p}")
            except Exception as e:  # noqa: BLE001
                info(f"存图失败: {e}")

    # ============================================================ 深度
    print("\n" + "=" * 66)
    print("深度相机")
    print("=" * 66, flush=True)
    depth = rig.get_depth()
    if depth is None or not depth.size:
        bad("深度无数据")
    else:
        finite = depth[np.isfinite(depth)]
        info(f"尺寸 {depth.shape}  dtype={depth.dtype}")
        info(f"有限值范围 {finite.min():.4f} ~ {finite.max():.4f} m")
        info(f"无效值(inf) 占比 {100.0 * (~np.isfinite(depth)).mean():.1f}%")

        if depth.dtype != np.float32:
            bad(f"dtype 应为 float32，实际 {depth.dtype}")
        else:
            ok("dtype 为 float32")

        import omni.usd
        from pxr import Gf, UsdGeom

        st = omni.usd.get_context().get_stage()
        cam_prim = st.GetPrimAtPath(rig.cfg_camera["camera"]["prim_path"])
        world_m = UsdGeom.XformCache().GetLocalToWorldTransform(cam_prim)
        box_center_w = Gf.Vec3d(*((BOX_MIN + BOX_MAX) / 2.0))   # 实测中心
        p_cam = world_m.GetInverse().Transform(box_center_w)

        h, w = depth.shape

        info(f"测试物中心在相机坐标系下 ({p_cam[0]:+.4f}, {p_cam[1]:+.4f}, {p_cam[2]:+.4f})")
        if p_cam[2] >= -1e-6:
            bad("测试物不在相机前方（相机朝向可能不对）")
            u = v = None
            expect = TEST_BOX_DISTANCE_M
        else:
            u, v = project_to_pixel(rig, box_center_w)
            info(f"投影到像素 ({u}, {v})，图像尺寸 {w}×{h}")

            cam_pos = world_m.ExtractTranslation()
            front_x = float(BOX_MIN[0])                              # 实测前表面
            direction = box_center_w - cam_pos
            t = (front_x - cam_pos[0]) / direction[0]
            hit = cam_pos + direction * t
            p_hit = world_m.GetInverse().Transform(hit)
            expect = -p_hit[2]
            info(f"射线与前表面交点世界坐标 ({hit[0]:.4f}, {hit[1]:.4f}, {hit[2]:.4f})")
            info(f"该点沿光轴距离 {expect:.4f} m  ← 深度期望值")
            info("（distance_to_image_plane 是沿光轴分量；且深度测的是最近表面，"
                 "不是物体中心）")

        if u is None or not (0 <= u < w and 0 <= v < h):
            bad(f"测试物投影落在画面外 (u,v)=({u},{v})，无法采样")
        else:
            # 先用 RGB 里的红色定位测试物**实际**所在像素。
            # 注意取 mask 的**质心**而不是 argmax：argmax 给的是最红的单个像素，
            # 可能落在棱角或高光处，拿它跟"箱体中心的投影"比不等价。
            import numpy as _np
            rgb_img = rig.get_rgb()
            if rgb_img is not None and rgb_img.size:
                c = rgb_img.astype(int)
                rmask = ((c[..., 0] > 120) & (c[..., 1] < 90) & (c[..., 2] < 90))
                if rmask.sum() < 20:
                    # 路径追踪下箱面可能在阴影内，靠红色相对强度定位同一标定物。
                    other = _np.maximum(c[..., 1], c[..., 2])
                    rmask = (c[..., 0] > 60) & (c[..., 0] > 2 * other + 20)
                if rmask.sum() < 20:
                    bad("无法从 RGB 定位红色测试箱，未完成深度投影自检")
                    rmask = None
            else:
                rmask = None

            if rmask is not None:
                rys, rxs = _np.nonzero(rmask)
                vx, vy = float(rxs.mean()), float(rys.mean())
                d_actual = float(depth[int(round(vy)), int(round(vx))])
                proj_err = math.hypot(vx - u, vy - v)
                info(f"测试物在图像中的实际质心 ({vx:.1f}, {vy:.1f})，"
                     f"深度 {d_actual:.4f} m")
                info(f"  投影预测 ({u}, {v})，偏差 {proj_err:.1f} px")

                # ---- 投影自检 ----
                # 判据用"投影预测中心 vs 渲染实测质心"的距离。
                #
                # 不用"预测宽度 vs 实测宽度"：测试箱是 FixedCuboid，它的
                # **包围盒尺寸与渲染尺寸不一致**（包围盒 0.25 m，渲染约 0.49 m），
                # 宽度比恒为 2.2 左右，反映的是资产问题不是标定问题。
                # 曾把这个 2.2 误当成相机内参标定系数，坑了很久。
                corners = _np.array([[x, y, z]
                                     for x in (BOX_MIN[0], BOX_MAX[0])
                                     for y in (BOX_MIN[1], BOX_MAX[1])
                                     for z in (BOX_MIN[2], BOX_MAX[2])])
                cuv = rig.project_world_to_image(corners)
                pred_w = float(cuv[:, 0].max() - cuv[:, 0].min())
                pred_h = float(cuv[:, 1].max() - cuv[:, 1].min())
                real_w = float(rxs.max() - rxs.min() + 1)
                real_h = float(rys.max() - rys.min() + 1)
                info(f"  包围盒 {pred_w:.0f}×{pred_h:.0f} px vs 渲染 "
                     f"{real_w:.0f}×{real_h:.0f} px（比 {real_w/pred_w:.2f}，"
                     f"FixedCuboid 渲染比包围盒大约 2 倍，属已知资产问题）")
                if proj_err <= 25.0:
                    ok(f"投影自检通过：预测中心与实测质心差 {proj_err:.1f} px")
                    result["projection_offset_px"] = float(proj_err)
                else:
                    bad(f"投影自检失败：预测中心与实测质心差 {proj_err:.0f} px —"
                        f"检查 sensor_setup.get_camera_pose() 的安装参数")

                if proj_err > 15:
                    note(f"投影与实际质心相差 {proj_err:.0f} px —— "
                         f"检查 sensor_setup.get_camera_pose() 的安装参数，"
                         f"本次深度采样以图像实际质心为准")
                if d_actual > 0 and math.isfinite(d_actual):
                    err_a = abs(d_actual - expect)
                    if err_a <= TOLERANCE_M:
                        ok(f"深度与几何一致（按图像实际位置）："
                           f"{d_actual:.4f} m vs 期望 {expect:.4f} m，"
                           f"误差 {err_a:.4f} m")
                        result["depth_median_m"] = d_actual
                        result["depth_expected_m"] = float(expect)
                        result["depth_error_m"] = err_a
                    else:
                        bad(f"深度误差 {err_a:.4f} m 超出容差 "
                            f"（实测 {d_actual:.4f} vs 期望 {expect:.4f}）")
                result["projection_offset_px"] = float(proj_err)

        result["depth_finite_min_m"] = float(finite.min())
        result["depth_finite_max_m"] = float(finite.max())

        if not args.no_save:
            try:
                from PIL import Image

                vis = np.nan_to_num(depth.copy(), posinf=0.0, neginf=0.0)
                vis = (np.clip(vis, 0, 5.0) / 5.0 * 255).astype(np.uint8)
                p = os.path.join(out_dir, "depth_vis.png")
                Image.fromarray(vis).save(p)
                info(f"深度可视化（0~5m 归一化）→ {p}")
            except Exception as e:  # noqa: BLE001
                info(f"存图失败: {e}")

    # ============================================================ 激光
    print("\n" + "=" * 66)
    print("二维激光雷达")
    print("=" * 66, flush=True)
    try:
        # 单帧只含约 60° 的一段扫描（10Hz 旋转，一帧约 1/6 圈）。
        # 真实系统同样是把流式扫描拼成完整一周，故此处跨帧累积。
        import omni.usd as _ou
        from pxr import UsdGeom as _UG
        _st = _ou.get_context().get_stage()
        _lp = _st.GetPrimAtPath(rig.cfg_lidar["lidar"]["prim_path"])
        if _lp and _lp.IsValid():
            _t = _UG.XformCache().GetLocalToWorldTransform(_lp).ExtractTranslation()
            info(f"激光世界位置 ({_t[0]:+.4f}, {_t[1]:+.4f}, {_t[2]:+.4f})")
        _bp = _st.GetPrimAtPath("/World/Robot/base_link")
        if _bp and _bp.IsValid():
            _t2 = _UG.XformCache().GetLocalToWorldTransform(_bp).ExtractTranslation()
            info(f"base_link 世界位置 ({_t2[0]:+.4f}, {_t2[1]:+.4f}, {_t2[2]:+.4f})")
        info(f"跨帧累积扫描（最多 {ACCUM_FRAMES} 轮）...")
        acc = {}
        frames_used = 0
        for _ in range(ACCUM_FRAMES):
            rig.update(steps=2, sim_app=app)
            f = rig.get_scan()
            rr = f.get("range") if f else None
            aa = f.get("azimuth") if f else None
            if rr is None or aa is None or not len(rr):
                continue
            frames_used += 1
            aa = np.degrees(np.asarray(aa, dtype=np.float64).reshape(-1))
            rr = np.asarray(rr, dtype=np.float64).reshape(-1)
            for a, d in zip(aa, rr):
                k = int(round(a * 2)) % 720
                if k not in acc or d < acc[k]:
                    acc[k] = d
        info(f"累积 {frames_used} 轮，覆盖 {len(acc)} 个方位角分箱")

        if not acc:
            bad("累积后仍无激光数据")
        else:
            keys = sorted(acc)
            az = np.radians(np.array(keys) / 2.0)
            r = np.array([acc[k] for k in keys], dtype=np.float64)
            finite = r[np.isfinite(r) & (r > 0)]
            info(f"合成扫描点数 {r.size}，有效 {finite.size}")

            if not finite.size:
                bad("合成扫描无有效点")
            else:
                spec = rig.cfg_lidar["lidar"]["spec"]
                info(f"距离范围 {finite.min():.4f} ~ {finite.max():.4f} m "
                     f"(型号量程 {spec['near_range_m']}~{spec['far_range_m']} m)")

                az_deg = np.degrees(az)
                span = float(az_deg.max() - az_deg.min())
                info(f"方位角 {az_deg.min():.1f}° ~ {az_deg.max():.1f}°，跨度 {span:.1f}°")
                if span >= 300.0:
                    ok(f"全周覆盖（跨度 {span:.1f}°）")
                else:
                    bad(f"非全周扫描（跨度仅 {span:.1f}°）")

                lidar_front_expect = float(BOX_MIN[0])   # 激光在水平面测距，期望=前表面 x
                sel = np.abs(((az_deg + 180) % 360) - 180) < 3.0
                n_sel = int(sel.sum())
                info(f"正前方 ±3° 内点数 {n_sel}")
                if not n_sel:
                    bad("方位角覆盖不含正前方")
                else:
                    front = r[sel]
                    front = front[np.isfinite(front) & (front > 0)]
                    if not front.size:
                        bad("正前方有效点全为无效值")
                    else:
                        d_front = float(np.median(front))
                        info(f"正前方距离中位数 {d_front:.4f} m "
                             f"（前表面几何期望 {lidar_front_expect:.4f} m）")
                        err = abs(d_front - lidar_front_expect)
                        if err <= TOLERANCE_M:
                            ok(f"激光量测与场景几何一致，误差 {err:.4f} m "
                               f"≤ 容差 {TOLERANCE_M} m")
                        else:
                            bad(f"激光误差 {err:.4f} m 超出容差 {TOLERANCE_M} m")
                        result["lidar_front_median_m"] = d_front
                        result["lidar_front_expected_m"] = lidar_front_expect
                        result["lidar_error_m"] = err

                # 自遮挡：激光不应看到自身车体
                near = finite[finite < 0.20]
                if near.size == 0:
                    ok("无自遮挡（0.20 m 内无返回）")
                else:
                    bad(f"疑似自遮挡：{near.size} 个点在 0.20 m 内，"
                        f"最近 {finite.min():.4f} m")

                result["lidar"] = {
                    "points": int(r.size), "valid": int(finite.size),
                    "range_min_m": float(finite.min()),
                    "range_max_m": float(finite.max()),
                    "azimuth_span_deg": span, "frames_used": frames_used,
                }

        # ---- 与深度交叉印证 ----
        dm = result.get("depth_median_m")
        dl = result.get("lidar_front_median_m")
        if dm and dl:
            ratio = dm / dl
            expect_ratio = math.cos(math.radians(20.0))
            info(f"深度/激光 = {ratio:.4f}（相机下俯 20°，理论≈cos20°={expect_ratio:.4f}）")
            if abs(ratio - expect_ratio) < 0.15:
                ok("深度与激光在几何上自洽")
            else:
                bad(f"深度与激光比例 {ratio:.4f} 偏离预期")

    except Exception as e:  # noqa: BLE001
        import traceback

        bad(f"激光取数异常: {e}")
        traceback.print_exc()

    # ============================================================ 汇总
    print("\n" + "=" * 66)
    if failures:
        print(f"传感器验证：❌ 失败 {len(failures)} 项")
        for f in failures:
            print(f"   - {f}")
    else:
        print("传感器验证：✅ 全部通过")
    print("=" * 66, flush=True)

    if not args.no_save:
        result["failures"] = failures
        result["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
        p = os.path.join(out_dir, "verify_result.json")
        with open(p, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"[verify] 结果 → {p}", flush=True)

    app.close()
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
