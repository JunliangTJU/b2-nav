"""
演示用相机工具：在场景里放一台相机并对准某个目标点。

为什么单独抽出来：录像脚本（障碍物演示、导航演示）都要建第三视角相机，
而朝向构造有两个容易踩的坑，集中写一次比分散复制安全。

两个坑（都实测过）：
  1. `Camera.set_local_pose(camera_axes="world")` 的约定是 (+X 前, +Z 上)，
     且绕 +Y 转 φ 时 +X → (cosφ, 0, -sinφ)，即 **φ > 0 才是朝下看**，
     所以 φ = -pitch。这个符号写反过，相机一直朝上看天花板。
  2. 新建的 `UsdGeom.Camera` prim 用 USD 默认焦距（focalLength=50），
     水平 FOV 只有约 24°（长焦）。按机器人相机的 108° 估构图会完全错 ——
     同一个物体在画面里会大十倍。必须显式设孔径与焦距。
"""

import math

import numpy as np


def qmul(a, b):
    """四元数相乘 (w,x,y,z)。结果相当于先施加 b 再施加 a。"""
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)


def look_quat(pos, target):
    """构造"从 pos 看向 target"的四元数（camera_axes='world' 约定）。

    光轴 = R(q)·(1,0,0)，up = R(q)·(0,0,1)；见文件头第 1 条。
    """
    p = np.asarray(pos, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    f = t - p
    f = f / np.linalg.norm(f)
    yaw = math.atan2(f[1], f[0])
    pitch = math.asin(max(-1.0, min(1.0, f[2])))      # 朝下为负
    phi = -pitch                                       # φ>0 = 朝下
    qz = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
    qy = (math.cos(phi / 2), 0.0, math.sin(phi / 2), 0.0)
    return qmul(qz, qy)


def make_camera(path, pos, target, res=(640, 480), hz=30.0, hfov_deg=75.0,
                aperture=2.0955):
    """在场景里建一台相机并对准 target。返回 Camera 对象。"""
    import omni.usd
    from pxr import UsdGeom

    from isaacsim.sensors.camera import Camera

    st = omni.usd.get_context().get_stage()
    prim = st.GetPrimAtPath(path)
    if not prim or not prim.IsValid():
        UsdGeom.Camera.Define(st, path)

    cam = Camera(prim_path=path, resolution=res, frequency=hz)
    cam.initialize()

    # 见文件头第 2 条：必须显式设光学参数
    cam.set_horizontal_aperture(float(aperture))
    hfov = math.radians(float(hfov_deg))
    cam.set_focal_length(float(aperture) / (2.0 * math.tan(hfov / 2.0)))

    # 位姿必须在 initialize() 之后设（否则会被覆盖）
    q = look_quat(pos, target)
    cam.set_local_pose(translation=[float(v) for v in pos],
                       orientation=[float(v) for v in q],
                       camera_axes="world")

    # 记下我们自己设的参数：project_world_to_pixel 用它算投影，
    # 不用 get_view_matrix_ros()（实测与渲染差 90° yaw，见 manifest）。
    cam.demo_pos = np.asarray(pos, dtype=np.float64)
    cam.demo_target = np.asarray(target, dtype=np.float64)
    cam.demo_hfov = hfov
    cam.demo_res = (int(res[0]), int(res[1]))
    return cam


def move_camera(cam, pos, target):
    """把已经建好的相机挪到新位置并对准 target（跟随相机用）。"""
    q = look_quat(pos, target)
    cam.set_local_pose(translation=[float(v) for v in pos],
                       orientation=[float(v) for v in q],
                       camera_axes="world")
    cam.demo_pos = np.asarray(pos, dtype=np.float64)
    cam.demo_target = np.asarray(target, dtype=np.float64)


def project_world_to_pixel(cam, points_world):
    """世界点 → 该相机的像素坐标。用于在画面上标出目标点。

    完全用建相机时给的位置/朝向/FOV 自己算，不读 get_view_matrix_ros()：
    后者实测与渲染差 90° yaw（见 runtime_manifest）。相机坐标系约定
    +X 前、+Y 左、+Z 上（与 sensor_setup 的 R_cam_in_base 一致）。
    """
    pos = np.asarray(cam.demo_pos, dtype=np.float64)
    fwd = np.asarray(cam.demo_target, dtype=np.float64) - pos
    fwd /= np.linalg.norm(fwd)
    left = np.cross([0.0, 0.0, 1.0], fwd)
    left /= np.linalg.norm(left)
    up = np.cross(fwd, left)

    W, H = cam.demo_res
    fx = W / (2.0 * math.tan(cam.demo_hfov / 2.0))
    cx, cy = W / 2.0, H / 2.0

    P = np.asarray(points_world, dtype=np.float64).reshape(-1, 3) - pos
    x = P @ fwd
    y = P @ left
    z = P @ up
    x = np.where(np.abs(x) < 1e-6, 1e-6, x)
    return np.column_stack([cx - fx * y / x, cy - fx * z / x])
