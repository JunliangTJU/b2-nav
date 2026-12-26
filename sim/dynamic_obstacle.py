"""
动态障碍：沿航点运动的**运动学**障碍体（实施文档 §5.4）。

设计取舍（§5.4 原文："首版采用带碰撞几何的运动学障碍体，通过仿真时间与
轨迹控制其运动；按固定路径运动不等于具备自主避障"）：

  - **运动学，不是动力学**：位姿由脚本按仿真时间直接算出来写进 xform，
    不受力驱动。这样轨迹完全可复现，测试才能对比。需要"被推动"的行为时
    再换成动力学物体（那是另一种实验）。
  - **必须带碰撞几何**：机器人撞上要能停住，激光要能扫到。
    用 FixedCuboid —— 它有 Collider 但无 RigidBody，脚本改 xform 时
    PhysX 会把它当作变换在变的静态碰撞体。障碍物速度是 0.2 m/s 量级，
    60 Hz 下每步只移动 3 mm，不存在穿透问题。
  - **不用动力学物体**：动力学物体要配质量、驱动、摩擦，参数一多，
    "轨迹没走对"和"物理没调对"就分不清了。

⚠️ 这不是具备自主避障能力的智能体。它只会沿预设航点走。
   测试目的是"考察机器人如何应对"，不是"考察障碍物多聪明"。

支持的三种行为（§5.4 的表）：
    横穿   crossing   —— 垂直穿过机器人的行进方向
    迎面   oncoming   —— 沿通道朝机器人驶来，可设初始延迟
    同向慢行 slow_ahead —— 在机器人前方同向慢速走，可设停留时间
三种行为的差别**只体现在航点、速度和停留时间上**，运动学部分完全相同，
所以本模块只实现通用的"航点 + 速度 + 停留"模型，行为差异交给配置。
"""

import math

import numpy as np


def _norm_angle(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _yaw_between(p0, p1):
    return math.atan2(p1[1] - p0[1], p1[0] - p0[0])


def _srgb_to_linear(c):
    """sRGB 分量 → 线性。USD 的颜色属性按线性解释，配置里写的是 sRGB。"""
    c = float(c)
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


class KinematicObstacle:
    """沿航点以恒定速度运动的障碍体。

    Args:
        prim_path: 创建的 prim 路径
        size: (sx, sy, sz) 实际尺寸，米
        waypoints: [(x, y), ...] 世界坐标航点
        speed_mps: 段间移动速度
        dwell_s: 每个航点的停留时间（秒）
        initial_delay_s: 出发前的延迟（"迎面"行为靠它控制出现时机）
        loop: True 循环往返；False 走完停在最后一点
        floor_z: 障碍物底面所贴的地面高度
            ⚠️ 必须显式给，不能假设 z=0 —— Simple Room 的地板在 -0.7696，
            仓库场景另有其值，写错的话障碍物会浮空或埋进地里。
        color: RGB
        name: 加入 world.scene 时的名字（None 则不加入）

    ⚠️ 障碍物的位姿每步由 update(sim_time) 直接写 xform，
       不能依赖 physics 自行积分。
    """

    def __init__(self, prim_path, size, waypoints, speed_mps, floor_z,
                 dwell_s=0.0, initial_delay_s=0.0, loop=True,
                 color=(0.85, 0.35, 0.10), world=None, name=None):
        from pxr import Gf, Usd, UsdGeom  # noqa: F401

        if len(waypoints) < 2:
            raise ValueError("至少需要两个航点")
        self.prim_path = prim_path
        self.size = tuple(float(v) for v in size)
        self.waypoints = [(float(p[0]), float(p[1])) for p in waypoints]
        self.speed = float(speed_mps)
        self.floor_z = float(floor_z)
        self.dwell = max(0.0, float(dwell_s))
        self.delay = max(0.0, float(initial_delay_s))
        self.loop = bool(loop)

        if self.speed <= 0:
            raise ValueError("速度必须为正")

        self._timeline = self._build_timeline()
        self.total_T = self._timeline[-1][1] if self._timeline else self.delay

        # ---- 建 prim ----
        import omni.usd

        st = omni.usd.get_context().get_stage()
        if st.GetPrimAtPath(prim_path) and st.GetPrimAtPath(prim_path).IsValid():
            st.RemovePrim(prim_path)

        p0 = self.waypoints[0]
        # ⚠️ FixedCuboid 的**实际边长 = scale²**（见 manifest 的
        # cuboid_scale_is_squared）。要得到 size，scale 必须取 sqrt。
        # 但它渲染出来的尺寸又和包围盒口径不一致（fixedcuboid_bbox_differs_from_render），
        # 所以这里不靠 FixedCuboid 的尺寸语义，改用 UsdGeom.Cube + size 显式指定。
        self.prim = self._make_prim(st, prim_path, p0, color)
        self._xf = UsdGeom.Xformable(self.prim)
        # _make_prim 已按 translate→orient 的标准顺序建好，这里只取不建
        ops = {o.GetOpName(): o for o in self._xf.GetOrderedXformOps()}
        self._op_t = ops["xformOp:translate"]
        self._op_r = ops["xformOp:orient"]

        self._t_applied = None
        self.update(0.0)

    # ------------------------------------------------------------ 构建
    def _make_prim(self, st, path, xy, color):
        """用 UsdGeom.Cube + size 建障碍体。

        为什么不用 FixedCuboid：它的"实际边长 = scale²"，
        而包围盒口径与渲染口径还不一致（这两个坑都记在 manifest 里）。
        做动态障碍必须确切知道障碍物多大 —— 用它就是一个未知量。
        """
        from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

        cube = UsdGeom.Cube.Define(st, path)
        # Cube.size 是**棱长**；要非立方体用 scale，但此处保持立方体 + scale
        cube.CreateSizeAttr(1.0)
        # ⚠️ 配置里的颜色是 **sRGB**，而 USD 的颜色属性一律按**线性**解释。
        #    直接把 #eb6834 的 (0.922,0.408,0.204) 当线性值用，
        #    显示出来是 (247,171,125) 的米色 —— 录像里跟仓库的纸箱一模一样，
        #    根本分不出哪个是"会动的障碍物"。必须先转线性。
        lin = [_srgb_to_linear(c) for c in color]
        cube.CreateDisplayColorAttr([Gf.Vec3f(*lin)])

        # 自发光材质：普通 displayColor 的亮度随光照变化极大，
        # 在仓库这种有阴影的场景里，暗处会几乎看不见（相机标定时踩过）。
        mat = UsdShade.Material.Define(st, path + "_mat")
        sh = UsdShade.Shader.Define(st, path + "_mat/shader")
        sh.CreateIdAttr("UsdPreviewSurface")
        # 自发光占主导，漫反射只留一点用来出立体感。
        # 之前 emissive 只给 0.35 倍、diffuse 给满，仓库灯光一照颜色就被
        # 冲淡成近乎白色的浅色，画面里看不清是哪个障碍物。
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(lin[0] * 0.15, lin[1] * 0.15, lin[2] * 0.15))
        _k = 0.85
        sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(lin[0] * _k, lin[1] * _k, lin[2] * _k))
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.9)
        sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI(cube.GetPrim()).Bind(mat)

        # ⚠️ UsdGeom.Cube 只有**几何**，没有碰撞。
        # 不加 CollisionAPI 的话机器人会直接穿过去（实测从 x=3.8 一路开到
        # x=-0.16，穿过 x=2.0 的障碍物），而 §5.4 要求"带碰撞几何"。
        # FixedCuboid 自带 CollisionAPI，但我们因为尺寸语义问题不用它，
        # 就得自己补上这一步。
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())

        # ⚠️ xformOpOrder 决定矩阵连乘顺序，USD 的约定是
        #   translate → orient → scale（得到 T·R·S）。
        # 先 AddScaleOp 再 AddTranslateOp 会得到 [scale, translate]，即 S·T ——
        # 平移量会被 scale 缩放，障碍物位置完全错。必须按标准顺序添加。
        xf = UsdGeom.Xformable(cube.GetPrim())
        op_t = xf.AddTranslateOp(precision=UsdGeom.XformOp.PrecisionDouble)
        op_r = xf.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble)
        op_s = xf.AddScaleOp(precision=UsdGeom.XformOp.PrecisionDouble)
        op_s.Set(Gf.Vec3d(*self.size))
        xf.SetXformOpOrder([op_t, op_r, op_s])
        return cube.GetPrim()

    # ------------------------------------------------------------ 轨迹
    def _build_timeline(self):
        """预算出 [(t0, t1, p0, p1), ...] 段表。

        每次 update 只需在表里二分/线性查找，避免逐步积分累积误差 ——
        位姿是**时间的纯函数**，所以同一个 t 永远给出同一个位姿，
        这样对比实验才可复现。
        """
        pts = list(self.waypoints)
        if self.loop:
            pts = pts + [pts[0]]          # 往返回到起点
        segs = []
        t = self.delay
        for i in range(len(pts) - 1):
            p0, p1 = pts[i], pts[i + 1]
            if i > 0:                      # 起点不停留（一开始就在那儿）
                t += self.dwell
            d = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            dur = d / self.speed if d > 1e-9 else 0.0
            segs.append((t, t + dur, p0, p1))
            t += dur
        return segs

    def pose_at(self, sim_time):
        """返回该时刻的 (x, y, yaw)。时间向前则循环。"""
        if not self._timeline:
            p = self.waypoints[0]
            return p[0], p[1], 0.0

        t = float(sim_time)
        if self.loop and self.total_T > 1e-9:
            t = t % self.total_T

        if t <= self._timeline[0][0]:
            p = self._timeline[0][2]
            return p[0], p[1], _yaw_between(self._timeline[0][2],
                                            self._timeline[0][3])

        for (t0, t1, p0, p1) in self._timeline:
            if t < t0:
                # 处在航点停留期：保持上一段的方向
                return p0[0], p0[1], _yaw_between(p0, p1)
            if t <= t1:
                if t1 - t0 < 1e-9:
                    return p1[0], p1[1], _yaw_between(p0, p1)
                f = (t - t0) / (t1 - t0)
                return (p0[0] + (p1[0] - p0[0]) * f,
                        p0[1] + (p1[1] - p0[1]) * f,
                        _yaw_between(p0, p1))

        last = self._timeline[-1]
        return last[3][0], last[3][1], _yaw_between(last[2], last[3])

    # ------------------------------------------------------------ 更新
    def update(self, sim_time):
        """把该时刻的位姿写进 prim。每个仿真步调用一次。"""
        from pxr import Gf

        x, y, yaw = self.pose_at(sim_time)
        z = self.floor_z + self.size[2] / 2.0     # 底面贴地
        self._op_t.Set(Gf.Vec3d(x, y, z))
        # 绕 Z 轴转 yaw：(w, x, y, z)
        self._op_r.Set(Gf.Quatd(math.cos(yaw / 2.0),
                                Gf.Vec3d(0.0, 0.0, math.sin(yaw / 2.0))))
        self._t_applied = sim_time
        self.last_pose = (x, y, yaw)
        return self.last_pose

    # ------------------------------------------------------------ 诊断
    def measured_center(self):
        """读回包围盒中心 —— 用来确认位姿真的写进去了。

        ⚠️ BBoxCache 有缓存，必须每次新建（复用会读到旧值）。
        曾经因为 xformOpOrder 顺序写错，平移量被 scale 缩放，
        障碍物根本没到指定位置，而代码看起来"设置成功了"。
        """
        import omni.usd
        from pxr import Usd, UsdGeom

        st = omni.usd.get_context().get_stage()
        bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        r = bc.ComputeWorldBound(self.prim).ComputeAlignedRange()
        return (np.array(r.GetMin()) + np.array(r.GetMax())) / 2.0

    def describe(self):
        lines = [f"障碍体 {self.prim_path}",
                 f"  尺寸 {self.size} m，速度 {self.speed:.2f} m/s，"
                 f"停留 {self.dwell:.1f} s，延迟 {self.delay:.1f} s，"
                 f"{'循环' if self.loop else '单程'}",
                 f"  地板 z={self.floor_z:+.3f}，"
                 f"障碍中心 z={self.floor_z + self.size[2]/2:+.3f}",
                 f"  周期 {self.total_T:.2f} s，航点："]
        for i, p in enumerate(self.waypoints):
            lines.append(f"    [{i}] ({p[0]:+.2f}, {p[1]:+.2f})")
        return "\n".join(lines)
