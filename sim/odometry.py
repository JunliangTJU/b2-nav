#!/usr/bin/env python3
"""
轮式里程计（实施文档 §6.3 / §7.1 / §7.2）

由左右轮关节转角增量推算车体位姿。与 §6.2 的差速逆运动学互为逆运算：

    正运动学（本模块）：
        Δs_L = r · Δθ_L
        Δs_R = r · Δθ_R
        Δs   = (Δs_L + Δs_R) / 2          线位移
        Δψ   = (Δs_R − Δs_L) / b          角位移
        x   += Δs · cos(ψ + Δψ/2)         中点积分，比直接欧拉更准
        y   += Δs · sin(ψ + Δψ/2)
        ψ   += Δψ

用法：
    from sim.odometry import WheelOdometry

    odom = WheelOdometry(bot)        # bot 是 RobotFactory 返回的 DifferentialDrive
    ...
    odom.update(dt)                  # 每个控制周期调用一次
    x, y, yaw = odom.pose
    odom.reset()

⚠️ 已知系统性误差（不是 bug，是物理事实）：
    本资产的轮式里程计有约 6.5% 的偏航尺度误差 —— 原地旋转时按轮速推算
    应为 114.59°，车体实际只转 107.11°，差值来自转弯时车轮打滑。
    详见 configs/sensors/odometry.yaml 的 note。**不要在此处做比例补偿**，
    否则 SLAM 验证和 IMU 融合对比都会失去意义。
"""

import importlib
import math
import os

import numpy as np

PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
ROBOT_CFG = os.path.join(PROJECT_ROOT, "configs", "robots", "jetbot.yaml")
ODOM_CFG = os.path.join(PROJECT_ROOT, "configs", "sensors", "odometry.yaml")


def _load_yaml(path):
    import yaml

    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _norm_angle(a):
    while a > math.pi:
        a -= 2 * math.pi
    while a < -math.pi:
        a += 2 * math.pi
    return a


class WheelOdometry:
    """轮式里程计。

    Args:
        drive: DifferentialDrive 实例（提供关节索引与读关节位置的通道）
        cfg:   里程计配置；None 则读 configs/sensors/odometry.yaml
        robot_cfg: 机器人标定配置；None 则读 configs/robots/jetbot.yaml
        noise: 覆盖配置中的噪声开关
    """

    def __init__(self, drive, cfg=None, robot_cfg=None, noise=None):
        self.drive = drive
        self.cfg = cfg or _load_yaml(ODOM_CFG)["odometry"]
        rcfg = robot_cfg or _load_yaml(ROBOT_CFG)

        # 几何参数一律来自实测标定，不重复定义
        geo = rcfg["geometry"]
        self.r = float(geo["wheel_radius_m"])
        self.b = float(geo["wheel_separation_m"])

        nc = dict(self.cfg.get("noise", {}))
        if noise is not None:
            nc["enabled"] = bool(noise)
        self.noise_enabled = bool(nc.get("enabled", False))
        self.quant = float(nc.get("quantization_rad", 0.0))
        self.gauss = float(nc.get("gaussian_std_rad", 0.0))

        self.reset()

    # ---------------------------------------------------------------- 状态
    def reset(self, x=0.0, y=0.0, yaw=0.0):
        self.x, self.y, self.yaw = float(x), float(y), float(yaw)
        self._prev = None          # 上一帧的轮子绝对转角
        self.path_length = 0.0     # 累计行驶路程（诊断用）

    @property
    def pose(self):
        return self.x, self.y, self.yaw

    # ---------------------------------------------------------------- 更新
    def _read_wheels(self):
        li, ri = self.drive._indices()
        p = np.array(self.drive.art.get_joint_positions(), dtype=np.float64)
        wl, wr = float(p[li]), float(p[ri])
        if self.noise_enabled:
            if self.quant > 0:
                wl = round(wl / self.quant) * self.quant
                wr = round(wr / self.quant) * self.quant
            if self.gauss > 0:
                wl += float(np.random.normal(0.0, self.gauss))
                wr += float(np.random.normal(0.0, self.gauss))
        return wl, wr

    def update(self, dt=None):
        """读一次轮子转角并积分一步。返回 (x, y, yaw)。"""
        wl, wr = self._read_wheels()

        if self._prev is None:
            self._prev = (wl, wr)
            return self.pose

        # ⚠️ 关节转角是多圈的，读数会绕回（实测圆弧测试中轮子转 4.9 圈，
        # 直接相减得到的是绕回跳变，偏航误差能到 157°）。
        # 把增量归一化到 [-π, π] —— 每步转角远小于 π，故可正确解绕。
        d_left = _norm_angle(wl - self._prev[0]) * self.r
        d_right = _norm_angle(wr - self._prev[1]) * self.r
        self._prev = (wl, wr)

        ds = 0.5 * (d_left + d_right)
        dyaw = (d_right - d_left) / self.b

        # 中点积分：先转半程再平移，比直接欧拉积分误差小一个量级
        self.x += ds * math.cos(self.yaw + 0.5 * dyaw)
        self.y += ds * math.sin(self.yaw + 0.5 * dyaw)
        self.yaw = _norm_angle(self.yaw + dyaw)
        self.path_length += abs(ds)

        return self.pose

    # ---------------------------------------------------------------- 便于比对
    def error_vs(self, truth_pose):
        """与真值位姿比较，返回 (位置误差 m, 偏航误差 deg)。"""
        tx, ty, tyaw = truth_pose
        pos_err = math.hypot(self.x - tx, self.y - ty)
        yaw_err = math.degrees(abs(_norm_angle(self.yaw - tyaw)))
        return pos_err, yaw_err
