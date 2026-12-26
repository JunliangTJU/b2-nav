#!/usr/bin/env python3
"""
传感器装配（实施文档 §6.1 / §6.3）

在 JetBot 车体上挂载 RGB-D 相机与二维激光雷达，并可另存为
assets/robots/jetbot_sensor_rig.usd（§6.1：避免不同场景中机器人参数漂移）。

用法：
    from sim.sensor_setup import SensorRig

    rig = SensorRig.attach(robot_prim="/World/Robot")
    world.step()
    rgb   = rig.get_rgb()        # (H, W, 3) uint8
    depth = rig.get_depth()      # (H, W) float32，单位米
    scan  = rig.get_scan()       # 激光帧字典

配置来自 configs/sensors/camera.yaml 与 lidar_2d.yaml。

设计要点：
  1. 相机位姿直接复用官方 JetBot 相机已算好的世界变换，不手工推导旋转 ——
     官方资产的安装角与俯仰是设计好的，照抄它的世界矩阵最稳妥。
  2. RGB 与深度出自同一个相机 prim，光学中心天然重合，满足 §6.3
     "深度与 RGB 对齐"的要求，无需再做外参标定。
  3. 激光装在车体正上方（高于底盘顶面 0.2263），保证 360° 无自遮挡。
"""

import importlib
import math
import os

import numpy as np

PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
SENSOR_CFG_DIR = os.path.join(PROJECT_ROOT, "configs", "sensors")

# 官方 JetBot 自带的相机，用作安装位姿的参考基准
REFERENCE_CAMERA = "/World/Robot/chassis/rgb_camera/jetbot_camera"

RIG_PRIM = "sensor_rig"


def _imp(names, attr=None):
    last = None
    for n in names:
        try:
            m = importlib.import_module(n)
            return getattr(m, attr) if attr else m
        except Exception as e:  # noqa: BLE001
            last = e
    raise ImportError(f"{names} 均不可用: {last}")


def _yaml(name):
    import yaml

    with open(os.path.join(SENSOR_CFG_DIR, name), encoding="utf-8") as f:
        return yaml.safe_load(f)


class SensorRig:
    """JetBot 的相机 + 激光装配。"""

    def __init__(self, camera, lidar, cfg_cam, cfg_lidar, imu=None, cfg_imu=None,
                 robot_prim="/World/Robot"):
        self.robot_prim = robot_prim
        self.camera = camera
        self.lidar = lidar
        self.imu = imu
        self.cfg_camera = cfg_cam
        self.cfg_lidar = cfg_lidar
        self.cfg_imu = cfg_imu

    def set_camera_pitch(self, pitch_deg):
        """Tilt the simulated RGB-D camera and keep its localization mount consistent."""
        import math
        pitch_deg = float(pitch_deg)
        mount = self.cfg_camera["camera"]["mount"]
        if self.camera is None or not math.isfinite(pitch_deg) or not -45 <= pitch_deg <= 45:
            raise ValueError("相机不可用或俯仰角无效")
        if mount.get("yaw_deg", 0) or mount.get("roll_deg", 0):
            raise ValueError("俯仰观察目前要求安装 yaw/roll 为零")
        phi = math.radians(-pitch_deg)
        self.camera.set_local_pose(translation=list(mount["translate"]),
            orientation=[math.cos(phi/2), 0.0, math.sin(phi/2), 0.0], camera_axes="world")
        mount["pitch_deg"] = pitch_deg

    # ------------------------------------------------------------ 装配
    @staticmethod
    def attach(robot_prim="/World/Robot", with_camera=True, with_lidar=True,
               with_imu=True, sim_app=None, world=None, camera_mount=None):
        cfg_cam = _yaml("camera.yaml")
        if camera_mount is not None:
            cfg_cam["camera"]["mount"].update(camera_mount)
        cfg_lidar = _yaml("lidar_2d.yaml")
        cfg_imu = _yaml("imu.yaml")

        import omni.usd
        from pxr import UsdGeom

        st = omni.usd.get_context().get_stage()

        # 传感器挂在 base_link（刚体）下 —— IMU 必须如此，相机/激光也随车体运动。
        # 新资产的刚体根是 base_link（旧资产是 chassis）。
        link = f"{robot_prim}/base_link"
        if not st.GetPrimAtPath(link):
            link = robot_prim
        print(f"      （传感器挂载父节点：{link}）", flush=True)

        camera = lidar = imu = None
        errors = []

        if with_camera:
            try:
                camera = SensorRig._attach_camera(st, robot_prim, cfg_cam)
            except Exception as e:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                errors.append(f"相机挂载失败: {type(e).__name__}: {e}")
        if with_lidar:
            try:
                lidar = SensorRig._attach_lidar(st, cfg_lidar)
            except Exception as e:  # noqa: BLE001
                errors.append(f"激光挂载失败: {e}")
        if with_imu:
            try:
                imu = SensorRig._attach_imu(st, cfg_imu, world)
            except Exception as e:  # noqa: BLE001
                errors.append(f"IMU 挂载失败: {e}")

        for e in errors:
            print(f"      ❌ {e}", flush=True)
        if not camera and not lidar and not imu:
            raise RuntimeError("传感器全部挂载失败：" + "; ".join(errors))

        # 让渲染器完成初始化
        for _ in range(5):
            if sim_app:
                sim_app.update()

        return SensorRig(camera, lidar, cfg_cam, cfg_lidar, imu, cfg_imu,
                         robot_prim=robot_prim)

    # ------------------------------------------------------------ IMU
    @staticmethod
    def _attach_imu(st, cfg, world=None):
        """挂载 IMU。

        与激光不同，IMUSensor 会自行创建 prim（走 IsaacSensorCreateImuSensor
        命令），不需要也不应预先建 Xform —— 预先建会让它走"使用已有 prim"
        的分支，要求该 prim 已带 IsaacImuSensor schema。

        ⚠️ 必须经 world.scene.add() 注册并随后 world.reset()，
        否则传感器读数的 is_valid 恒为 False，返回全零（实测静置时
        加速度模长 0.0 而非 9.81）。这与 articulation 是同一类问题。
        官方 IMU 测试即为此用法。
        """
        from pxr import Gf, UsdGeom

        ic = cfg["imu"]
        path = ic["prim_path"]

        if st.GetPrimAtPath(path) and st.GetPrimAtPath(path).IsValid():
            raise RuntimeError(f"{path} 已存在，IMUSensor 不会重建。请先清空该路径。")

        IMUSensor = _imp(["isaacsim.sensors.physics"], "IMUSensor")
        imu = IMUSensor(prim_path=path, name=ic["name"],
                        frequency=int(ic["frequency_hz"]))

        # prim 建好后再设安装位姿（IMU 的 orient 同激光一样已存在，不新增欧拉角 op）
        mt = ic["mount"]
        prim = st.GetPrimAtPath(path)
        if prim and prim.IsValid():
            xf = UsdGeom.Xformable(prim)
            ops = {op.GetOpName(): op for op in xf.GetOrderedXformOps()}
            t_op = ops.get("xformOp:translate") or xf.AddTranslateOp()
            t_op.Set(Gf.Vec3d(*mt["translate"]))

        imu.initialize()

        # 注册到 world.scene 并复位，传感器才会接到物理场景上（见上方说明）
        if world is not None:
            world.scene.add(imu)
            world.reset()
            for _ in range(5):
                world.step(render=False)

        print(f"      ✅ IMU 已挂载 {path}", flush=True)
        print(f"         {ic['frequency_hz']} Hz  安装位置 {mt['translate']}"
              f"  已注册到 world.scene: {world is not None}", flush=True)
        return imu

    # ------------------------------------------------------------ 相机
    @staticmethod
    def _attach_camera(st, robot_prim, cfg):
        from pxr import Gf, UsdGeom

        cc = cfg["camera"]
        path = cc["prim_path"]
        res = tuple(cc["resolution"])
        hz = float(cc["frequency_hz"])
        clip = tuple(cc["optics"]["clipping_range"])

        # ---- 1. 建 prim ----
        cam_prim = st.GetPrimAtPath(path)
        if not cam_prim or not cam_prim.IsValid():
            cam_prim = UsdGeom.Camera.Define(st, path).GetPrim()

        # ---- 2. 创建相机对象并初始化 ----
        Camera = _imp(["isaacsim.sensors.camera"], "Camera")
        cam = Camera(prim_path=path, resolution=res, frequency=hz)
        cam.initialize()

        # ---- 2b. 光学参数：必须用 Camera 类的 setter ----
        #
        # ⚠️ 单位陷阱（曾造成长期误判，务必看完再改）
        #
        # USD 相机的 focalLength / horizontalAperture 属性按惯例以
        # **场景单位的 1/10** 计，Camera 类读写时都除以 10
        # （见 isaacsim/sensors/camera/camera_view.py 的 get_focal_lengths）。
        # 所以直接往 prim 写 0.75，类读出来是 0.075 —— 差 10 倍。
        #
        # 之前配置里写 focal=0.75，实际生效 0.075，
        # 孔径也没设成功（用的是 USD 默认 20.955 → 读回 2.0955），
        # 实际水平 FOV 是 171.8° 而不是以为的 114.7°。
        # 由此产生约 36 px 的投影偏差；因为该偏差与位姿设置方法无关
        # （手写 xformOp 与 set_local_pose 结果相同），
        # 一度被误判成"相机安装角有问题"，还据此做了抬升和俯仰扫描 ——
        # 整个排查方向是错的。根因只是单位。
        #
        # 用类的 setter 即可，它自己会做 ×10；并且**读回校验**，
        # 以后任何单位或覆盖问题都会当场炸出来，不会再潜伏成 36 px 偏差。
        UsdGeom.Camera(cam_prim).CreateClippingRangeAttr().Set(Gf.Vec2f(*clip))
        want_f = float(cc["optics"]["focal_length"])
        want_ha = float(cc["optics"]["horizontal_aperture"])
        cam.set_focal_length(want_f)
        cam.set_horizontal_aperture(want_ha)   # 会按分辨率宽高比自动定垂轴
        got_f, got_ha = cam.get_focal_length(), cam.get_horizontal_aperture()
        got_va = cam.get_vertical_aperture()
        if abs(got_f - want_f) > 1e-6 or abs(got_ha - want_ha) > 1e-6:
            raise RuntimeError(
                f"光学参数设置未生效：焦距 期望 {want_f} 实际 {got_f}；"
                f"水平孔径 期望 {want_ha} 实际 {got_ha}。"
                f"检查是否绕过了 Camera 的 setter（单位是场景单位的 1/10）。")
        print(f"         内参已校验 focal={got_f:.4f} "
              f"孔径={got_ha:.4f}×{got_va:.4f}  "
              f"FOV 水平={math.degrees(cam.get_horizontal_fov()):.1f}° "
              f"垂直={math.degrees(cam.get_vertical_fov()):.1f}°", flush=True)

        # ---- 3. 设位姿（必须在 initialize() 之后）----
        #
        # 用 Camera 类自带的 set_local_pose，不要手工构造旋转矩阵。
        # 其 camera_axes="world" 的约定是 (+Z up, +X forward)，与 base_link
        # 完全一致 —— 因此**单位四元数即"光轴朝 +X、上方朝 +Z"**。
        #
        # ⚠️ 俯仰符号（曾搞反，相机一直朝上看）
        #
        # 绕 +Y 转 φ 把 +X 映射到 (cos φ, 0, -sin φ)。要朝下看需 -sin φ < 0，
        # 即 φ > 0。所以「pitch_deg = -15（下俯）」对应的旋转角是 **+15**，
        # 即 φ = -pitch_deg。
        # 之前写成 φ = pitch_deg，结果相机不是下俯 15° 而是**上仰 15°** ——
        # 读 prim 变换确认过：配置 -15° 时 prim 光轴是 +15.1°。
        # 这个符号错误让"相机该不该抬高"的讨论从一开始就建立在错误画面上。
        mt = cc["mount"]
        pitch_deg = float(mt.get("pitch_deg", 0.0))
        phi = math.radians(-pitch_deg)          # 见上：φ = -pitch_deg 才朝下
        qw, qy = math.cos(phi / 2.0), math.sin(phi / 2.0)
        cam.set_local_pose(translation=list(mt["translate"]),
                           orientation=[qw, 0.0, qy, 0.0],   # (w, x, y, z)
                           camera_axes="world")

        # 读回校验：从 prim 世界变换取光轴（USD 相机沿 -Z 看），算俯仰角。
        # 不校验的话，符号/约定再出错也不会有人发现。
        _M = UsdGeom.XformCache().GetLocalToWorldTransform(
            st.GetPrimAtPath(path))
        _R = [[_M[i][j] for j in range(3)] for i in range(3)]
        _f = [_R[0][2] * -1.0, _R[1][2] * -1.0, _R[2][2] * -1.0]   # R @ (0,0,-1)
        _n = math.sqrt(sum(v * v for v in _f)) or 1.0
        _elev = math.degrees(math.asin(max(-1.0, min(1.0, _f[2] / _n))))
        # 光轴仰角与 pitch_deg 同号：都为负表示朝下。
        _want_elev = pitch_deg
        if abs(_elev - _want_elev) > 2.0:
            raise RuntimeError(
                f"相机俯仰校验失败：配置 pitch_deg={pitch_deg} "
                f"（期望光轴仰角 {_want_elev:+.1f}°），实测仰角 {_elev:+.1f}°。"
                f"检查 set_local_pose 的旋转方向约定。")

        # ---- 4. 深度 annotator（initialize 只挂了 rgb）----
        cam.add_distance_to_image_plane_to_frame()

        print(f"      ✅ 相机已挂载 {path}  {res[0]}×{res[1]} @{hz}Hz", flush=True)
        print(f"         安装点 {mt['translate']}  配置俯仰 {pitch_deg:+.1f}°"
              f"  实测光轴仰角 {_elev:+.1f}°  (camera_axes='world')", flush=True)
        return cam

    # ------------------------------------------------------------ 激光
    @staticmethod
    def _attach_lidar(st, cfg):
        from pxr import Gf, UsdGeom

        lc = cfg["lidar"]
        path = lc["prim_path"]

        # 不能让 prim 预先存在：LidarRtx 发现路径已存在时，会要求它是带
        # IsaacRtxLidarSensorAPI 的 Camera prim，否则直接抛异常。
        # 路径不存在时它才会走 IsaacSensorCreateRtxLidar 命令自己创建。
        if st.GetPrimAtPath(path) and st.GetPrimAtPath(path).IsValid():
            raise RuntimeError(
                f"{path} 已存在，LidarRtx 不会重建。请先清空该路径再挂载。"
            )

        LidarRtx = _imp(["isaacsim.sensors.rtx"], "LidarRtx")
        lidar = LidarRtx(prim_path=path, name=lc["name"],
                         config_file_name=lc["config_file"])

        # prim 建好后再设置安装位姿。
        # 注意：IsaacSensorCreateRtxLidar 建出的 prim 已带
        # xformOp:translate / orient / scale，不能再用 AddTranslateOp()（会报已存在），
        # 也不能混入 rotateXYZ —— USD 不允许四元数(orient)与欧拉角(rotateXYZ)混用。
        mt = lc["mount"]
        prim = st.GetPrimAtPath(path)
        if prim and prim.IsValid():
            xf = UsdGeom.Xformable(prim)
            ops = {op.GetOpName(): op for op in xf.GetOrderedXformOps()}
            t_op = ops.get("xformOp:translate") or xf.AddTranslateOp()
            t_op.Set(Gf.Vec3d(*mt["translate"]))

            pitch = mt.get("pitch_deg", 0.0)
            yaw = mt.get("yaw_deg", 0.0)
            roll = mt.get("roll_deg", 0.0)
            if any(abs(a) > 1e-9 for a in (pitch, yaw, roll)):
                # 只改已有的 orient（四元数），不新增欧拉角 op
                q = Gf.Rotation(Gf.Vec3d(0, 0, 1), yaw) * \
                    Gf.Rotation(Gf.Vec3d(0, 1, 0), pitch) * \
                    Gf.Rotation(Gf.Vec3d(1, 0, 0), roll)
                o_op = ops.get("xformOp:orient")
                if o_op is None:
                    raise RuntimeError(
                        f"{path} 无 orient op，无法设置旋转；"
                        f"现有 op={list(ops)}（不要改成 rotateXYZ，会与 quaternion 冲突）"
                    )
                o_op.Set(q.GetQuat())

        lidar.initialize()

        # 默认帧里只有 rendering_frame / rendering_time，扫描数据必须显式挂载。
        # Ranges 是距离数组，Azimuth 是每点方位角 —— 二维扫描取这两项。
        lidar.add_range_data_to_frame()
        lidar.add_azimuth_data_to_frame()
        lidar.add_horizontal_resolution_to_frame()

        print(f"      ✅ 激光已挂载 {path}", flush=True)
        print(f"         型号配置 {lc['config_file']}  安装高度 z={mt['translate'][2]}m",
              flush=True)
        try:
            info_hfov = lidar.get_horizontal_fov()
            info_dr = lidar.get_depth_range()
            print(f"         水平视场 {info_hfov:.1f}°  量程 {info_dr[0]:.2f}~{info_dr[1]:.2f} m",
                  flush=True)
        except Exception:  # noqa: BLE001
            pass
        return lidar

    # ------------------------------------------------------------ 取数
    def update(self, steps=1, sim_app=None, rt_subframes=1):
        """推进传感器采样。多传感器运行时传入 sim_app 并先播放时间线。

        在 Isaac Sim 4.5 的无窗口模式下，app.update() 可以同时驱动 RGB-D
        和 RTX 激光。须保留视口对象并在启动导航前核对实时数据。
        激光为旋转式扫描，首帧需要约一秒仿真时间。
        不传 sim_app 的回退方式只供单相机使用，可能中断激光采集。
        """
        if sim_app is not None:
            for _ in range(steps):
                sim_app.update()
            return

        # 未提供 sim_app 时的退路。注意这会破坏激光管线，仅适用于只取图像的场合。
        import omni.replicator.core as rep

        for _ in range(steps):
            rep.orchestrator.step(rt_subframes=rt_subframes)

    def get_intrinsics(self):
        """返回相机内参 K（3×3）。

        直接用 Camera.get_intrinsics_matrix()，**不要**再乘任何"标定系数"。

        ⚠️ 曾经在这里乘过一个 2.222 的"渲染标定系数"，那是错的，已撤销：
        当时用 FixedCuboid 当标尺，而它的**包围盒尺寸与渲染尺寸不一致**
        （包围盒报 0.25 m，渲染出来约 0.49 m），据此推出的"类报 fx 偏小
        2.222 倍"是标尺本身错了造成的假象。
        改用无歧义的球体标记物实测后：类报 fx=229.06，
        横向差分实测 fx≈237.5、按球直径实测 ≈233 —— 三者一致，
        类报内参在 3.6% 以内，可用。
        """
        import numpy as _np
        return _np.array(self.camera.get_intrinsics_matrix(), dtype=_np.float64)

    def get_camera_pose(self):
        """返回相机在**世界系**下的真实位姿 (位置, 旋转矩阵 R)。

        ⚠️ 不要用 camera.get_view_matrix_ros() —— 它取自 prim 的 xform，
        而 `set_local_pose(camera_axes="world")` 写进 prim 的朝向
        与**渲染实际光轴差 90° 偏航**：prim 的 -Z 读出来是 (0, -0.966, -0.257)
        （朝机器人右侧），而画面明明是朝正前方的。
        用它做投影会得到完全错误的结果。

        这里改为按配置里的安装参数直接构造：相机在 base_link 系下
        平移 mount.translate、偏航 0、下俯 |pitch_deg|，base_link 再取实际世界位姿。
        该模型已被实测验证：标记物置于相机正前方同高处成像于 v=179，
        模型预测 v = 240 - 229*tan(15°) = 178.6 ✓。
        """
        import math as _m

        import omni.usd
        from pxr import Usd, UsdGeom

        st = omni.usd.get_context().get_stage()
        link = st.GetPrimAtPath(self.robot_prim + "/base_link") or \
            st.GetPrimAtPath(self.robot_prim)
        M = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(link)
        base_p = np.array([float(M[3][0]), float(M[3][1]), float(M[3][2])])
        base_R = np.array([[M[i][j] for j in range(3)] for i in range(3)])

        mt = self.cfg_camera["camera"]["mount"]
        off = np.array([float(v) for v in mt["translate"]])
        pos = base_p + base_R @ off

        # 直接按光轴方向构造正交基，不要用欧拉角连乘 ——
        # 符号极易搞反（实测把"下俯"转成了"上仰"，投影 v 偏 132 px）。
        pit = _m.radians(float(mt.get("pitch_deg", 0.0)))   # 负 = 朝下
        yaw = _m.radians(float(mt.get("yaw_deg", 0.0)))
        # base_link 系：+X 前、+Y 左、+Z 上
        fwd_b = np.array([_m.cos(pit) * _m.cos(yaw),
                          _m.cos(pit) * _m.sin(yaw),
                          _m.sin(pit)])
        fwd_b /= np.linalg.norm(fwd_b)
        left_b = np.cross(np.array([0.0, 0.0, 1.0]), fwd_b)
        left_b /= np.linalg.norm(left_b)
        up_b = np.cross(fwd_b, left_b)
        R_cam_in_base = np.column_stack([fwd_b, left_b, up_b])
        return pos, base_R @ R_cam_in_base

    def project_world_to_image(self, points_world):
        """世界坐标点 → 像素坐标 (u, v)。

        模型：p_cam = R^T (P_world - C)，光轴 +Z、右 +X、下 +Y，
        再 u = fx * X/Z + cx，v = fy * Y/Z + cy。
        （相机系取 +Z 朝前是为了和 K 的约定一致。）
        """
        import numpy as _np
        P = _np.asarray(points_world, dtype=_np.float64).reshape(-1, 3)
        C, R = self.get_camera_pose()
        # 相机系：Z 前、X 右、Y 下。base_link 系是 X 前、Y 左、Z 上，
        # 故 X_cam = +Y_base? 不 —— 用轴映射：
        #   前(+X_base) → Z_cam；左(+Y_base) → -X_cam（右为负）；上(+Z_base) → -Y_cam
        A = _np.array([[0.0, -1.0, 0.0],     # X_cam = -Y_base
                       [0.0, 0.0, -1.0],     # Y_cam = -Z_base
                       [1.0, 0.0, 0.0]])     # Z_cam = +X_base
        D = P - C
        Dc = (D @ R) @ A.T                   # 世界 → base_link → 相机系
        K = self.get_intrinsics()
        uvw = (K @ Dc.T).T
        return uvw[:, :2] / uvw[:, 2:3]

    def get_rgb(self):
        """返回 (H, W, 3) uint8 RGB；相机不可用时返回 None。

        相机挂载失败时若直接解引用 self.camera 会抛 AttributeError，
        而 Isaac Sim 在渲染回调里遇到未捕获异常会**段错误**，
        把一条清楚的"相机失败"变成 core dump。这里返回 None，
        让调用方按"传感器不可用"处理。
        """
        if self.camera is None:
            return None
        return self.camera.get_rgb()

    def get_depth(self):
        """返回 (H, W) float32 深度，单位米（distance_to_image_plane）；不可用时 None。"""
        if self.camera is None:
            return None
        return self.camera.get_depth()

    def get_scan(self):
        """返回激光当前帧原始数据（含 ranges / azimuth 等）。"""
        return self.lidar.get_current_frame()

    def scan_ranges(self):
        """把激光帧解析成按方位角排序的距离数组。"""
        f = self.get_scan()
        if not f:
            return None, None
        # ⚠️ 实际键是**单数** "range" / "azimuth"（见上述原始帧的 keys）。
        # 原写法只找 "Ranges"/"ranges"，永远取不到 —— 这个函数一直是坏的，
        # 只是之前的脚本都直接用 get_scan() 手工取，没走到这里。
        # 另外不能用 `a or b`：值是 numpy 数组时 `or` 会抛
        # "truth value of an array is ambiguous"，必须显式判 None。
        r = f.get("range")
        if r is None:
            r = f.get("ranges")
        if r is None:
            r = f.get("Ranges")
        az = f.get("azimuth")
        if az is None:
            az = f.get("Azimuth")
        if r is None:
            return None, None
        r = np.asarray(r, dtype=np.float32)
        az = np.asarray(az, dtype=np.float32) if az is not None else None
        return r, az

    # ------------------------------------------------------------ 另存
    def save(self, path, robot_prim="/World/Robot"):
        """另存为项目机器人资产（§6.1 的 jetbot_sensor_rig.usd）。

        只导出机器人子树：对官方 jetbot.usd 的引用 + 项目自加的 sensor_rig 层。
        不导出 /World/Environment 等场景内容 —— 场景应当引用本文件，
        而不是把本文件塞满某个特定场景。
        """
        import omni.usd
        from pxr import Sdf, Usd

        st = omni.usd.get_context().get_stage()
        os.makedirs(os.path.dirname(path), exist_ok=True)

        if os.path.exists(path):
            os.remove(path)

        src = st.GetRootLayer()
        dst = Sdf.Layer.CreateNew(path)
        # 目标层里父 prim 必须先存在，CopySpec 才不会失败
        tmp = Usd.Stage.Open(dst)
        tmp.DefinePrim("/World")
        Sdf.CopySpec(src, robot_prim, dst, robot_prim)
        dst.Save()
        return path


def main():
    """独立运行：装配传感器并把结果另存为 jetbot_sensor_rig.usd。"""
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--save", action="store_true", help="另存传感器资产")
    ap.add_argument("--out", default=os.path.join(
        PROJECT_ROOT, "assets", "robots", "jetbot_sensor_rig.usd"))
    args = ap.parse_args()

    import yaml

    manifest_path = os.path.join(PROJECT_ROOT, "configs", "runtime_manifest.yaml")
    with open(manifest_path, encoding="utf-8") as f:
        manifest = yaml.safe_load(f)
    asset_root = manifest["simulation"]["asset_root"]
    robot_usd = asset_root + manifest["assets"]["robots"]["jetbot"]["path"]

    print("[sensor] 启动 Isaac Sim ...", flush=True)
    # 注意：isaacsim.simulation_app 的属性是惰性解析的，
    # 用 importlib + getattr 取不到 SimulationApp，必须直接 from-import。
    from isaacsim.simulation_app import SimulationApp

    app = SimulationApp({"headless": True})

    from isaacsim.core.utils.stage import add_reference_to_stage

    add_reference_to_stage(usd_path=robot_usd, prim_path="/World/Robot")

    # 加一个场景，否则相机只看到虚空、激光也打不到东西
    scene = manifest["assets"]["scenes"]["room_debug"]["path"]
    add_reference_to_stage(usd_path=asset_root + scene, prim_path="/World/Environment")
    for _ in range(5):
        app.update()

    print("[sensor] 装配 ...", flush=True)
    rig = SensorRig.attach(sim_app=app)

    # 深度 annotator 需要若干帧才填充数据，RGB 也需要渲染帧。
    # 传入 sim_app，使用 app.update() 一起驱动相机和激光。
    print("[sensor] 等待渲染帧 ...", flush=True)
    rgb = depth = None
    for i in range(20):
        rig.update(sim_app=app)
        rgb = rig.get_rgb()
        depth = rig.get_depth()
        if rgb is not None and rgb.size and depth is not None and depth.size:
            print(f"[sensor] 第 {i+1} 帧取到完整数据", flush=True)
            break

    print(f"[sensor] RGB   shape={None if rgb is None else rgb.shape}"
          f" dtype={None if rgb is None else rgb.dtype}", flush=True)
    print(f"[sensor] Depth shape={None if depth is None else depth.shape}"
          f" dtype={None if depth is None else depth.dtype}", flush=True)
    if depth is not None and depth.size:
        print(f"[sensor] Depth 范围 {float(depth.min()):.4f} ~ {float(depth.max()):.4f} m",
              flush=True)

    if args.save:
        p = rig.save(args.out)
        print(f"[sensor] 已保存 → {p}", flush=True)

    app.close()


if __name__ == "__main__":
    main()
