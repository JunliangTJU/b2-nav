#!/usr/bin/env python3
"""
机器人装配与差速控制（实施文档 §6.1 / §6.2）

用法：
    from sim.robot_factory import RobotFactory

    world = ...                      # 已创建的 Isaac Sim World
    bot = RobotFactory.load(world)   # 加载并注册 JetBot
    bot.drive(v=0.25, omega=0.0)     # 直行
    bot.stop()

标定参数来自 configs/robots/jetbot.yaml（实测值，非示例值）。
复现标定：~/isaacsim/python.sh scripts/calibrate_drive.py --all --save

设计要点（均为实测踩坑后固化）：
  1. articulation 必须经 world.scene.add() 注册，否则 world.reset() 不恢复其状态，
     表现为重置后位姿残留、关节句柄返回 None，§12.1 的连续 10 次重置无法通过。
  2. 零指令后关节速度读数会残留 ~0.25 rad/s 且不衰减，但轮子实际已停。
     判断是否停稳要看累计关节转角，不能只看速度读数。
  3. 轮距用几何包围盒值，不用关节锚点间距（两者差 20%）。
"""

import importlib
import math
import os

import numpy as np

PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
MANIFEST_PATH = os.path.join(PROJECT_ROOT, "configs", "runtime_manifest.yaml")
ROBOT_CFG_PATH = os.path.join(PROJECT_ROOT, "configs", "robots", "jetbot.yaml")


def _imp(names, attr=None):
    """按顺序尝试多个模块路径（兼容新旧命名空间）。"""
    last = None
    for n in names:
        try:
            m = importlib.import_module(n)
            return getattr(m, attr) if attr else m
        except Exception as e:  # noqa: BLE001
            last = e
    raise ImportError(f"{names} 均不可用: {last}")


def _yaml_load(path):
    import yaml

    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


class DifferentialDrive:
    """JetBot 差速控制器。

    §6.2 公式：
        left_wheel_speed  = (v - omega * b / 2) / r
        right_wheel_speed = (v + omega * b / 2) / r
    本资产实测符号映射为正，公式可直接使用（见 jetbot.yaml 的 signs 段）。
    """

    def __init__(self, articulation, cfg):
        self.art = articulation
        self._cfg = cfg
        geo = cfg["geometry"]
        self.r = float(geo["wheel_radius_m"])
        self.b = float(geo["wheel_separation_m"])
        self.fwd_sign = float(cfg.get("signs", {}).get("forward", 1))
        self.max_wheel_speed = float(
            cfg.get("limits", {}).get("max_wheel_speed_rad_s", 30.0)
        )
        # 关节索引惰性解析：articulation 要等 world.reset() 后才绑定，
        # 在 __init__ 里读 dof_names 会拿到 None。
        self._li = None
        self._ri = None

    def _indices(self):
        if self._li is None:
            names = self.art.dof_names
            if names is None:
                raise RuntimeError(
                    "articulation 尚未初始化（dof_names 为 None）。"
                    "请先调用 world.reset()，再下达控制指令。"
                )
            names = list(names)
            self._li = names.index(self._cfg["joints"]["left"])
            self._ri = names.index(self._cfg["joints"]["right"])
        return self._li, self._ri

    # ---------------------------------------------------------------- 控制
    def wheel_speeds(self, v, omega):
        """把车体速度 (v, omega) 换算成两轮角速度，并做限幅。"""
        wl = self.fwd_sign * (v - omega * self.b / 2.0) / self.r
        wr = self.fwd_sign * (v + omega * self.b / 2.0) / self.r
        lim = self.max_wheel_speed
        if abs(wl) > lim or abs(wr) > lim:
            scale = lim / max(abs(wl), abs(wr))
            wl, wr = wl * scale, wr * scale
        return wl, wr

    def drive(self, v, omega):
        """下达车体速度指令（线速度 m/s，角速度 rad/s）。返回实际轮速。"""
        li, ri = self._indices()
        wl, wr = self.wheel_speeds(v, omega)
        vec = np.zeros(self.art.num_dof)
        vec[li] = wl
        vec[ri] = wr
        self.art.set_joint_velocities(vec)
        return wl, wr

    def stop(self):
        """归零。注意速度读数可能残留，判定停稳请看关节转角。"""
        return self.drive(0.0, 0.0)

    # ---------------------------------------------------------------- 观测
    def wheel_positions(self):
        li, ri = self._indices()
        p = np.array(self.art.get_joint_positions())
        return float(p[li]), float(p[ri])

    def wheel_velocity_readout(self):
        """关节速度读数。⚠️ 停稳后仍可能残留 ~0.25 rad/s，不可单独用作停稳判据。"""
        li, ri = self._indices()
        w = np.array(self.art.get_joint_velocities())
        return float(w[li]), float(w[ri])

    def is_stopped(self, prev_positions, tol=0.02):
        """按关节转角判断是否真正停住（而非看速度读数）。"""
        cur = np.array(self.art.get_joint_positions())
        return float(np.abs(cur - np.array(prev_positions)).max()) < tol

    def pose(self):
        """返回 (x, y, yaw)。"""
        p, q = self.art.get_world_pose()
        w, x, y, z = q
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        return float(p[0]), float(p[1]), float(yaw)


class RobotFactory:
    """JetBot 加载与装配。"""

    @staticmethod
    def load(world, name="jetbot", spawn_translate=None, ground=None):
        """加载 JetBot 并注册到 world.scene。

        Args:
            world: 已创建的 Isaac Sim World
            name: 场景对象名
            spawn_translate: 出生位置，默认取 jetbot.yaml 的 spawn_translate
            ground: 预留（地面由调用方负责）

        Returns:
            DifferentialDrive 实例
        """
        import omni.usd

        cfg = _yaml_load(ROBOT_CFG_PATH)
        manifest = _yaml_load(MANIFEST_PATH)
        asset_root = manifest["simulation"]["asset_root"]

        robot_cfg = manifest["assets"]["robots"]["jetbot"]
        usd_path = asset_root + robot_cfg["path"]
        prim_path = cfg["robot"]["prim_path"]

        t = spawn_translate or cfg["robot"].get("spawn_translate") or [0, 0, 0]
        if any(abs(v) > 1e-9 for v in t):
            from pxr import UsdGeom

            from isaacsim.core.utils.stage import add_reference_to_stage

            add_reference_to_stage(usd_path=usd_path, prim_path=prim_path)
            st = omni.usd.get_context().get_stage()
            x = UsdGeom.Xformable(st.GetPrimAtPath(prim_path))
            x.ClearXformOpOrder()
            x.AddTranslateOp().Set(tuple(t))
        else:
            from isaacsim.core.utils.stage import add_reference_to_stage

            add_reference_to_stage(usd_path=usd_path, prim_path=prim_path)

        Art = _imp(
            ["isaacsim.core.prims", "omni.isaac.core.articulations"],
            "SingleArticulation",
        )
        art = Art(prim_path=prim_path, name=name)
        # 关键：必须注册，否则 world.reset() 不恢复其状态（见模块 docstring 要点 1）
        world.scene.add(art)

        return DifferentialDrive(art, cfg)

    @staticmethod
    def add_ground(prim_path="/World/GroundPlane", z=0.0):
        GP = _imp(
            ["isaacsim.core.api.objects", "omni.isaac.core.objects"], "GroundPlane"
        )
        return GP(prim_path=prim_path, z_position=z)
