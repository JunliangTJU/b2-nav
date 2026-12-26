#!/usr/bin/env python3
"""
相机标定：用已知世界点解投影矩阵，反推内参与位姿。

用法：
    ~/isaacsim/python.sh scripts/calibrate_camera.py
    ~/isaacsim/python.sh scripts/calibrate_camera.py --save

为什么这么做，而不是继续按 Isaac 的约定算：
    Camera.get_view_matrix_ros() 取自 prim 的 xform，而
    set_local_pose(camera_axes="world") 写进 prim 的朝向与渲染实际光轴
    差约 90° 偏航 —— 按它算出的成像位置与渲染实测差 132 px。
    与其继续猜约定，不如直接测量：把标记物放到一批**已知世界坐标**处，
    记录它成像在哪，再由对应关系解投影矩阵，不依赖任何轴向/单位约定。

结论（2026-10-03）：
    内参本身没问题（类报 fx=229.06，实测 237.5/233）—— 问题在位姿。
    本脚本现用于验证内参与位姿模型；投影走
    sim/sensor_setup.SensorRig.project_world_to_image()。

方法：
    1. 在相机视场内的方位×俯仰×距离网格上采样一批世界坐标点
    2. 标记物依次移到各点，渲染，取色块质心作为像素观测
    3. Hartley 归一化 DLT 解 3×4 投影矩阵 P
    4. RQ 分解 P = K[R|t]，得到内参 K 与相机位姿
    5. 留出点交叉验证，报告重投影误差

输出：
    configs/sensors/camera_calibration.yaml   标定结果（K、位姿、误差）
    outputs/runs/sensors/camera_calib.json    原始对应点与统计
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import yaml

PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
sys.path.insert(0, PROJECT_ROOT)

# ⚠️ FixedCuboid 的实际边长 = scale²（实测：scale=0.5 → 0.25 m）。
# 直接写 MARKER_SIZE=0.06 会得到 3.6 mm 的小方块，根本不可见，
# 而画面里其他品红色像素会被误当成标记物 —— 曾经就是这样得到
# 一堆假观测，标定 RMSE 595 px、K 完全退化。
# ⚠️ 标记物必须是**球体**，不能用立方体。
# 立方体偏离光轴时会多露出侧面，轮廓质心被拽偏，且偏移量随位置变化 ——
# 实测等间距横向移动得到的 Δu 是 30.6/81.0/71.1（应相等），
# 非线性的输入输出会让 DLT 完全失效（RANSAC 只认 8/36 内点）。
# 球体的轮廓椭圆中心恰是球心投影，无此偏差：同条件下 Δu 恒为 -34.3。
MARKER_EDGE = 0.20          # m，球体**直径**（够大才在各距离都稳检）
MARKER_SIZE = math.sqrt(MARKER_EDGE)   # 传给 FixedCuboid 的 scale
MARKER_COLOR = (1.0, 0.0, 1.0)   # 品红 —— 房间是灰/木/白/天蓝，不会撞色


# ---------------------------------------------------------------- DLT
def hartley_3d(P):
    """3D 点的 Hartley 归一化：质心移到原点，平均距离缩放到 √3。"""
    P = np.asarray(P, dtype=np.float64)
    c = P.mean(axis=0)
    d = np.linalg.norm(P - c, axis=1).mean()
    s = math.sqrt(3.0) / d if d > 1e-12 else 1.0
    T = np.array([[s, 0, 0, -s * c[0]],
                  [0, s, 0, -s * c[1]],
                  [0, 0, s, -s * c[2]],
                  [0, 0, 0, 1.0]])
    return T


def hartley_2d(uv):
    """2D 点的 Hartley 归一化：质心移到原点，平均距离缩放到 √2。"""
    uv = np.asarray(uv, dtype=np.float64)
    c = uv.mean(axis=0)
    d = np.linalg.norm(uv - c, axis=1).mean()
    s = math.sqrt(2.0) / d if d > 1e-12 else 1.0
    T = np.array([[s, 0, -s * c[0]],
                  [0, s, -s * c[1]],
                  [0, 0, 1.0]])
    return T


def dlt_ransac(world, uv, thresh_px=2.5, iters=600, seed=0):
    """RANSAC 版 DLT：抗少量错检/遮挡造成的假观测。

    实测有约 5% 的观测是错的（标记物被遮挡或只看到一部分），
    这些外点会把普通 DLT 彻底带偏（曾得到 RMSE 595 px 的退化解）。
    """
    rng = np.random.default_rng(seed)
    n = len(world)
    best = None
    best_in = None
    for _ in range(iters):
        idx = rng.choice(n, size=6, replace=False)
        try:
            P = dlt(world[idx], uv[idx])
        except Exception:  # noqa: BLE001
            continue
        e = project(P, world) - uv
        d = np.sqrt((e ** 2).sum(axis=1))
        inl = d < thresh_px
        if best_in is None or inl.sum() > best_in.sum():
            best, best_in = P, inl
    if best is None:
        return dlt(world, uv), np.ones(n, dtype=bool)
    if best_in.sum() >= 6:
        best = dlt(world[best_in], uv[best_in])
        e = project(best, world) - uv
        d = np.sqrt((e ** 2).sum(axis=1))
        best_in = d < thresh_px
        if best_in.sum() >= 6:
            best = dlt(world[best_in], uv[best_in])
    return best, best_in


def dlt(world, uv):
    """直接线性变换解投影矩阵 P（3×4），world (n,3) → uv (n,2)。"""
    world = np.asarray(world, dtype=np.float64)
    uv = np.asarray(uv, dtype=np.float64)
    T3 = hartley_3d(world)
    T2 = hartley_2d(uv)
    X = (T3 @ np.hstack([world, np.ones((len(world), 1))]).T).T[:, :3]
    x = (T2 @ np.hstack([uv, np.ones((len(uv), 1))]).T).T[:, :2]

    A = []
    for (X1, X2, X3), (u, v) in zip(X, x):
        A.append([X1, X2, X3, 1, 0, 0, 0, 0, -u * X1, -u * X2, -u * X3, -u])
        A.append([0, 0, 0, 0, X1, X2, X3, 1, -v * X1, -v * X2, -v * X3, -v])
    A = np.asarray(A)
    _, _, Vt = np.linalg.svd(A)
    Pn = Vt[-1].reshape(3, 4)
    return np.linalg.inv(T2) @ Pn @ T3


def decompose(P):
    """把 P = K[R|t] 分解出内参 K 与位姿。RQ 分解。"""
    M = P[:, :3]
    # RQ：翻转后做 QR
    J = np.array([[0.0, 0, 1], [0, 1, 0], [1, 0, 0]])
    Q_, R_ = np.linalg.qr((J @ M).T)
    K = J @ R_.T @ J
    R = J @ Q_.T
    # 令 K 对角为正
    S = np.diag(np.sign(np.diag(K)))
    K = K @ S
    R = S @ R
    if np.linalg.det(R) < 0:
        K = -K
        R = -R
    K = K / K[2, 2]
    t = np.linalg.inv(K) @ P[:, 3]
    return K, R, t


def project(P, world):
    world = np.atleast_2d(np.asarray(world, dtype=np.float64))
    h = np.hstack([world, np.ones((len(world), 1))])
    q = (P @ h.T).T
    return q[:, :2] / q[:, 2:3]


def rot_to_euler_zyx(R):
    """旋转矩阵 → (yaw, pitch, roll)，度。用于和配置里的安装角对照。"""
    sy = -R[2, 0]
    sy = max(-1.0, min(1.0, sy))
    pitch = math.asin(sy)
    if abs(sy) < 0.9999:
        yaw = math.atan2(R[1, 0], R[0, 0])
        roll = math.atan2(R[2, 1], R[2, 2])
    else:
        yaw = math.atan2(-R[0, 1], R[1, 1])
        roll = 0.0
    return math.degrees(yaw), math.degrees(pitch), math.degrees(roll)


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", action="store_true", help="写入标定配置")
    ap.add_argument("--n-az", type=int, default=5)
    ap.add_argument("--n-el", type=int, default=4)
    ap.add_argument("--holdout", type=int, default=5, help="每 N 个点留 1 个做验证")
    args = ap.parse_args()

    from isaacsim.simulation_app import SimulationApp

    app = SimulationApp({"headless": False})     # 相机必须带窗口

    import omni.timeline
    import omni.usd
    from pxr import Gf, Usd, UsdGeom
    from isaacsim.core.api import World
    from isaacsim.core.api.objects import FixedCuboid
    from isaacsim.core.utils.stage import add_reference_to_stage

    from sim.robot_factory import RobotFactory
    from sim.sensor_setup import SensorRig

    with open(os.path.join(PROJECT_ROOT, "configs/runtime_manifest.yaml"),
              encoding="utf-8") as f:
        mf = yaml.safe_load(f)
    root = mf["simulation"]["asset_root"]

    print("[calib] 加载场景与机器人 ...", flush=True)
    world = World(stage_units_in_meters=1.0)
    add_reference_to_stage(
        usd_path=root + mf["assets"]["scenes"]["room_debug"]["path"],
        prim_path="/World/Environment")
    bot = RobotFactory.load(world)
    world.reset()
    rig = SensorRig.attach(with_camera=True, with_lidar=False, with_imu=False,
                           sim_app=app, world=world)
    if rig.camera is None:
        print("❌ 相机不可用", flush=True)
        app.close()
        return 2
    omni.timeline.get_timeline_interface().play()
    print("[calib] 预热 ...", flush=True)
    rig.update(steps=200, sim_app=app)

    st = omni.usd.get_context().get_stage()
    cam_path = rig.cfg_camera["camera"]["prim_path"]
    cam_prim = st.GetPrimAtPath(cam_path)

    M = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(cam_prim)
    R_wc = np.array([[M[i][j] for j in range(3)] for i in range(3)])
    cam_pos = np.array([float(M[3][0]), float(M[3][1]), float(M[3][2])])
    # USD 相机沿 -Z 看、+Y 朝上
    fwd = R_wc @ np.array([0.0, 0.0, -1.0])
    right = R_wc @ np.array([1.0, 0.0, 0.0])
    up = R_wc @ np.array([0.0, 1.0, 0.0])
    print(f"[calib] 相机世界位置 {np.round(cam_pos,4)}", flush=True)
    print(f"[calib] 光轴 {np.round(fwd,4)}  "
          f"仰角 {math.degrees(math.asin(fwd[2])):+.2f}°", flush=True)

    # 地板高度。
    # ⚠️ 不能用 /World/Environment 包围盒的 z 最小值 —— 实测是 -3.8456，
    # 那是整个建筑外壳的最低点，不是地板。用它当"地面"会把一大批采样点
    # 放到地板**以下**（埋在地里），标记物当然检不到，检到的都是别的东西，
    # 拟合结果全是垃圾。
    # 地板真值 -0.7696 来自 manifest 的 simple_room_floor_at_negative_z 约束，
    # 与机器人落稳后的 base_link 高度一致。
    floor_z = -0.7696
    rp_g, _ = bot.art.get_world_pose()
    # 用机器人实际落稳高度做二次校验
    if abs(float(rp_g[2]) - floor_z) > 0.05:
        floor_z = float(rp_g[2])
    print(f"[calib] 地板高度 z = {floor_z:.4f}"
          f"（机器人落稳于 {float(rp_g[2]):.4f}）", flush=True)

    # ⚠️ 标记物用 UsdGeom.Cube + size 属性，**不要用 FixedCuboid**。
    # FixedCuboid 的 scale 语义是"实际边长 = scale²"，但实测渲染出来的
    # 尺寸与 BBoxCache 报的不一致 —— 报 0.10 m，渲染出来约 0.4 m（大 4 倍），
    # 色块横跨 280 px。用它做标定，标记物的真实尺寸就是未知的，
    # 而"已知世界坐标"正是整个标定方法的立足点。
    # Cube.size 直接就是棱长，无歧义。
    from pxr import Sdf, UsdShade
    cube = UsdGeom.Sphere.Define(st, "/World/CalibMarker")
    cube.CreateRadiusAttr(MARKER_EDGE / 2.0)
    # 自发光材质：普通 displayColor 的渲染亮度随光照变化极大
    # （实测同一标记物近处最大色差只有 65、远处 132），
    # 固定阈值要么漏检要么把周围的半透明光晕一起框进来。
    # 自发光后颜色与光照无关，阈值可以卡得很干净。
    mat = UsdShade.Material.Define(st, "/World/CalibMat")
    shd = UsdShade.Shader.Define(st, "/World/CalibMat/Shader")
    shd.CreateIdAttr("UsdPreviewSurface")
    shd.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0, 0, 0))
    shd.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(*MARKER_COLOR))
    shd.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
    shd.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    mat.CreateSurfaceOutput().ConnectToSource(shd.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI(cube.GetPrim()).Bind(mat)
    marker_prim = cube.GetPrim()
    _xf = UsdGeom.Xformable(marker_prim)
    m_op = (dict((o.GetOpName(), o) for o in _xf.GetOrderedXformOps())
            .get("xformOp:translate") or _xf.AddTranslateOp())
    m_op.Set(Gf.Vec3d(0.0, 0.0, floor_z - 5.0))
    for _ in range(8):
        world.step(render=False)
    rig.update(steps=8, sim_app=app)

    # 校验实际直径
    _bc0 = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    _r0 = _bc0.ComputeWorldBound(marker_prim).ComputeAlignedRange()
    edge_meas = float(_r0.GetMax()[0] - _r0.GetMin()[0])
    print(f"[calib] 标记物直径（包围盒）{edge_meas:.5f} m，目标 {MARKER_EDGE}",
          flush=True)

    # 把标记物放到相机正前方 1.2 m 的已知位置，量它在画面里的实际像素宽度，
    # 反推"渲染实际用的 fx × 棱长"。这同时验证了尺寸与焦距量级。
    _test_p = np.array([float(rp_g[0]) + 1.2, float(rp_g[1]), cam_pos[2] - 0.15])
    m_op.Set(Gf.Vec3d(*[float(v) for v in _test_p]))
    for _ in range(8):
        world.step(render=False)
    rig.update(steps=8, sim_app=app)
    _rgb0 = rig.get_rgb()
    _c0 = _rgb0.astype(int)
    _m0 = (_c0[..., 0] > 110) & (_c0[..., 2] > 110) & (_c0[..., 1] < 80)
    if _m0.sum() > 20:
        _ys0, _xs0 = np.nonzero(_m0)
        _w0 = float(_xs0.max() - _xs0.min() + 1)
        _h0 = float(_ys0.max() - _ys0.min() + 1)
        # 相机到标记物的水平距离
        _d0 = abs(float(_test_p[0]) - cam_pos[0])
        print(f"[calib] 尺寸自检：球直径 {MARKER_EDGE} m 放在相机前 "
              f"{_d0:.3f} m，画面实测 {_w0:.0f}×{_h0:.0f} px → "
              f"fx ≈ {_w0 * _d0 / MARKER_EDGE:.1f}", flush=True)

    fx_guess = 500.0

    # ---- 生成采样点 ----
    #
    # ⚠️ 采样点**不能**按 prim 的 -Z 轴去撒。
    # 实测该 prim 的 -Z 是 (0, -0.9664, -0.2572) —— 朝机器人**右侧**，
    # 而渲染画面明明是朝正前方的。prim 的轴与渲染的光轴不是一回事，
    # 按它撒点会全部落到视野外（实测 60 个候选一个都没采到）。
    #
    # 改为在机器人正前方的**世界坐标网格**里撒点，靠渲染检测来筛。
    # 这样完全不依赖任何轴向约定。
    print(f"[calib] prim 旋转矩阵 R_wc =\n{np.round(R_wc,4)}", flush=True)
    print(f"[calib]   R_wc @ (0,0,-1) = {np.round(fwd,4)}  ← prim 的 -Z，"
          f"与渲染光轴不符", flush=True)

    robot_x, robot_y = float(rp_g[0]), float(rp_g[1])
    tan_h = math.tan(math.radians(30.0))       # 水平半视场保守取 30°
    tan_up = math.tan(math.radians(10.0))      # 光轴之上约 10°
    tan_dn = math.tan(math.radians(38.0))      # 光轴之下约 38°
    z_floor = floor_z + MARKER_SIZE * 0.6

    cand = []
    for d in (0.80, 1.15, 1.60, 2.20):
        z_hi = cam_pos[2] + d * tan_up
        z_lo = max(z_floor, cam_pos[2] - d * tan_dn)
        if z_hi - z_lo < 0.06:
            continue
        for yf in (-0.75, -0.25, 0.25, 0.75):
            yy = robot_y + yf * tan_h * d
            for zf in (0.15, 0.5, 0.85):
                zz = z_lo + zf * (z_hi - z_lo)
                cand.append(((robot_x + d, yy, zz), d, yf, zf))
    print(f"[calib] 候选采样点 {len(cand)} 个（正前方 0.7~2.8 m，"
          f"横向 ±30°，纵向贴合可见范围）", flush=True)

    # ---- 逐个采点 ----
    obs_w, obs_uv, kept = [], [], []
    for i, (p, d, a, e) in enumerate(cand):
        # ⚠️ 直接写 prim 的 xformOp:translate，不用 marker.set_world_pose()。
        # 实测 set_world_pose 只在第一次调用生效，之后标记物原地不动 ——
        # 所有观测的世界坐标都变成同一个点，拟合必然发散。
        m_op.Set(Gf.Vec3d(float(p[0]), float(p[1]), float(p[2])))
        for _ in range(4):
            world.step(render=False)
        rig.update(steps=4, sim_app=app)

        # 读回校验。⚠️ BBoxCache 有缓存，必须每次新建（复用会读到旧值）。
        _bc2 = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        _r2 = _bc2.ComputeWorldBound(marker_prim).ComputeAlignedRange()
        _a, _b2 = np.array(_r2.GetMin()), np.array(_r2.GetMax())
        p_meas = (_a + _b2) / 2.0
        move_err = float(np.linalg.norm(p_meas - np.asarray(p)))
        if move_err > 0.02:
            print(f"[calib]   ⚠️ 第 {i} 点未移到位：请求 {np.round(p,3)} "
                  f"实测 {np.round(p_meas,3)} 差 {move_err*1000:.0f} mm",
                  flush=True)
            continue
        p = p_meas

        rgb = rig.get_rgb()
        if rgb is None or not rgb.size:
            continue
        c = rgb.astype(int)
        # 品红色差：红蓝都显著高于绿。场景里没有品红，不会误检。
        score = np.minimum(c[..., 0] - c[..., 1], c[..., 2] - c[..., 1])
        m = score > 120          # 取自发光核心，滤掉半透明光晕
        n = int(m.sum())
        if n < 12:
            continue                     # 太小/不可见 → 丢弃
        ys, xs = np.nonzero(m)
        u, v = float(xs.mean()), float(ys.mean())
        # 贴边说明只看到一部分，质心不可信
        if xs.min() <= 2 or xs.max() >= rgb.shape[1] - 3 \
           or ys.min() <= 2 or ys.max() >= rgb.shape[0] - 3:
            continue
        # 连通域：取最大的一块。自发光核心很干净，但远处可能有零星像素，
        # 要求"恰好一块"会把好点也卡掉（实测只剩 2 个有效点）。
        from scipy import ndimage as _nd
        _lbl, _nlab = _nd.label(m)
        if _nlab == 0:
            continue
        _sizes = _nd.sum(m, _lbl, range(1, _nlab + 1))
        _big = int(_sizes.argmax()) + 1
        m = (_lbl == _big)
        n = int(m.sum())
        if n < 30:
            continue

        if len(obs_w) < 6:
            from PIL import Image as _Im
            _dp = os.path.join(PROJECT_ROOT, "outputs/runs/sensors")
            os.makedirs(_dp, exist_ok=True)
            _Im.fromarray(rgb).save(os.path.join(_dp, f"calib_dbg_{len(obs_w)}.png"))
            print(f"[calib]   采样 {len(obs_w)}: 世界 "
                  f"{np.round(p,3)} → 像素 ({u:.1f},{v:.1f}) 面积 {n}", flush=True)
        obs_w.append(p)
        obs_uv.append([u, v])
        kept.append({"world": [float(t) for t in p], "uv": [u, v], "area": n,
                     "dist": float(d)})
        if (i + 1) % 10 == 0:
            print(f"[calib]   已采 {len(obs_w)}/{i+1} ...", flush=True)

    m_op.Set(Gf.Vec3d(0.0, 0.0, floor_z - 5.0))
    print(f"[calib] 有效采样点 {len(obs_w)} / 候选 {len(cand)}", flush=True)
    if len(obs_w) < 8:
        print("❌ 有效点太少，无法标定", flush=True)
        app.close()
        return 2

    W = np.array(obs_w)
    UV = np.array(obs_uv)

    # ---- 拟合 + 留出验证 ----
    ho = np.zeros(len(W), dtype=bool)
    ho[::args.holdout] = True
    if ho.all():
        ho[:] = False
    tr = ~ho

    P_all, inliers = dlt_ransac(W, UV)
    W_i, UV_i = W[inliers], UV[inliers]
    print(f"[calib] RANSAC 内点 {int(inliers.sum())}/{len(W)}"
          f"（剔除 {int((~inliers).sum())} 个外点）", flush=True)

    # 留出验证：在 RANSAC 内点上重做，避免被外点污染
    ho_i = np.zeros(len(W_i), dtype=bool)
    ho_i[::args.holdout] = True
    _tr = ~ho_i
    P_tr = dlt(W_i[_tr], UV_i[_tr]) if _tr.sum() >= 6 else P_all

    def rmse(P, X, Y):
        e = project(P, X) - Y
        return float(np.sqrt((e ** 2).sum(axis=1).mean())), e

    r_all, _ = rmse(P_all, W_i, UV_i)
    r_tr, _ = rmse(P_tr, W_i[_tr], UV_i[_tr])
    r_ho, e_ho = (rmse(P_tr, W_i[ho_i], UV_i[ho_i]) if ho_i.any()
                  else (float("nan"), None))

    print(f"\n[calib] ===== 拟合结果 =====", flush=True)
    print(f"[calib] 内点拟合  重投影 RMSE = {r_all:.3f} px  （{len(W_i)} 点）", flush=True)
    print(f"[calib] 训练集    重投影 RMSE = {r_tr:.3f} px  （{int(_tr.sum())} 点）", flush=True)
    print(f"[calib] 留出集    重投影 RMSE = {r_ho:.3f} px  （{int(ho_i.sum())} 点）",
          flush=True)

    K, R, t = decompose(P_all)
    C = -R.T @ t                     # 相机世界位置（由 P 反推）
    yaw, pitch, roll = rot_to_euler_zyx(R)

    print(f"\n[calib] ===== 内参 K（由 P 分解）=====", flush=True)
    print(f"[calib]   fx = {K[0,0]:9.3f}   fy = {K[1,1]:9.3f}", flush=True)
    print(f"[calib]   cx = {K[0,2]:9.3f}   cy = {K[1,2]:9.3f}", flush=True)
    print(f"[calib]   s  = {K[0,1]:9.5f}  （0 表示无像素斜切）", flush=True)
    print(f"[calib]   水平 FOV = {2*math.degrees(math.atan(K[0,2]/K[0,0])):.2f}°  "
          f"垂直 FOV = {2*math.degrees(math.atan(K[1,2]/K[1,1])):.2f}°", flush=True)

    print(f"\n[calib] ===== 相机位姿（由 P 反推）=====", flush=True)
    print(f"[calib]   位置 {np.round(C,4)}", flush=True)
    print(f"[calib]   prim 位置 {np.round(cam_pos,4)}   "
          f"差 {np.linalg.norm(C-cam_pos)*1000:.1f} mm", flush=True)
    print(f"[calib]   欧拉角 yaw={yaw:+.2f}° pitch={pitch:+.2f}° roll={roll:+.2f}°",
          flush=True)
    print(f"[calib]   （配置安装角：pitch=-15°，水平 FOV 标称 64.5°）", flush=True)
    print(f"[calib]   位置相对 base_link："
          f"{(C - np.array([0.115, 1.0, -0.7696]))}", flush=True)

    # 残差随 u、v、距离的分布——用于判断是否还有未建模的系统误差
    if e_ho is not None and len(e_ho):
        print(f"\n[calib] 留出点残差 (du, dv)：", flush=True)
        for k in range(min(12, len(e_ho))):
            print(f"[calib]   ({e_ho[k,0]:+7.2f}, {e_ho[k,1]:+7.2f}) px", flush=True)

    rec = {"n_points": len(W), "n_train": int(tr.sum()), "n_holdout": int(ho.sum()),
           "rmse_all_px": r_all, "rmse_train_px": r_tr, "rmse_holdout_px": r_ho,
           "K": K.tolist(), "R": R.tolist(), "t": t.tolist(),
           "camera_world": C.tolist(), "prim_world": cam_pos.tolist(),
           "yaw_deg": yaw, "pitch_deg": pitch, "roll_deg": roll,
           "observations": kept,
           "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}

    rp = os.path.join(PROJECT_ROOT, "outputs/runs/sensors")
    os.makedirs(rp, exist_ok=True)
    with open(os.path.join(rp, "camera_calib.json"), "w", encoding="utf-8") as fh:
        json.dump(rec, fh, ensure_ascii=False, indent=1)
    print(f"\n[calib] 原始对应点 → outputs/runs/sensors/camera_calib.json", flush=True)

    if args.save:
        out = os.path.join(PROJECT_ROOT, "configs/sensors/camera_calibration.yaml")
        with open(out, "w", encoding="utf-8") as fh:
            fh.write("# 相机标定结果 —— 由 scripts/calibrate_camera.py 实测生成，勿手改\n")
            fh.write("# 方法：已知世界坐标标记物 → 像素观测 → 归一化 DLT → RQ 分解\n")
            fh.write(f"# 生成时间 {rec['timestamp']}\n")
            fh.write(f"# 重投影 RMSE：全量 {r_all:.3f} px / "
                     f"留出 {r_ho:.3f} px（{int(ho.sum())} 点）\n")
            fh.write("#\n# 用法：投影一律走此 P 或 K+R|t，不要用 "
                     "Camera.get_intrinsics_matrix()\n\n")
            fh.write("calibration:\n")
            fh.write(f"  image_size: [{rig.cfg_camera['camera']['resolution'][0]}, "
                     f"{rig.cfg_camera['camera']['resolution'][1]}]\n")
            fh.write(f"  rmse_all_px: {r_all:.3f}\n")
            fh.write(f"  rmse_holdout_px: {r_ho:.3f}\n")
            fh.write(f"  n_points: {len(W)}\n")
            fh.write("  K:   # 3x3，行主序\n")
            for row in K:
                fh.write("    - [" + ", ".join(f"{v:.6f}" for v in row) + "]\n")
            fh.write("  R:   # 3x3，世界→相机 旋转（行主序）\n")
            for row in R:
                fh.write("    - [" + ", ".join(f"{v:.8f}" for v in row) + "]\n")
            fh.write("  t:   # 世界→相机 平移\n")
            fh.write("    - [" + ", ".join(f"{v:.6f}" for v in t) + "]\n")
            fh.write("  P:   # 3x4 完整投影矩阵，可直接 u,v = P @ [X,Y,Z,1]\n")
            for row in P_all:
                fh.write("    - [" + ", ".join(f"{v:.8f}" for v in row) + "]\n")
            fh.write("  camera_world_position: ["
                     + ", ".join(f"{v:.6f}" for v in C) + "]\n")
            fh.write(f"  euler_deg: {{yaw: {yaw:.3f}, pitch: {pitch:.3f}, "
                     f"roll: {roll:.3f}}}\n")
            fh.write(f"  fov_deg: {{horizontal: "
                     f"{2*math.degrees(math.atan(K[0,2]/K[0,0])):.2f}, vertical: "
                     f"{2*math.degrees(math.atan(K[1,2]/K[1,1])):.2f}}}\n")
        print(f"[calib] 标定配置 → {out}", flush=True)

    app.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
