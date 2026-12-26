#!/usr/bin/env python3
"""
IMU 数据处理（实施文档 §2.1 / §7.1）

Isaac Sim 的 IMUSensor 直接给出角速度、线加速度与姿态四元数，
但**没有内置噪声模型**。本模块负责：
  1. 按配置叠加噪声与零偏（模拟真实 MEMS IMU）
  2. 由陀螺积分出偏航角（融合轮式里程计时要用的量）

用法：
    from sim.imu import ImuIntegrator

    imu = ImuIntegrator(rig.imu)     # rig 是 SensorRig
    ...
    imu.update(dt)
    yaw = imu.yaw

与 sim/odometry.py 的分工：
    里程计  —— 线位移可靠，角位移有 5.5% 系统性偏差（打滑）
    IMU     —— 角速度可靠（不受打滑影响），位置不可用（二次积分发散）
    两者互补，融合后同时得到可靠的线位移与角位移。
"""

import math
import os

import numpy as np

PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
IMU_CFG = os.path.join(PROJECT_ROOT, "configs", "sensors", "imu.yaml")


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


class ImuIntegrator:
    """读取 IMU、叠加噪声、积分陀螺得到偏航角。"""

    def __init__(self, imu_sensor, cfg=None, noise=None):
        self.sensor = imu_sensor
        self.cfg = cfg or _load_yaml(IMU_CFG)["imu"]

        nc = dict(self.cfg.get("noise", {}))
        if noise is not None:
            nc["enabled"] = bool(noise)
        self.noise_enabled = bool(nc.get("enabled", False))
        self.gyro_std = math.radians(float(nc.get("gyro_std_dps", 0.0)))
        self.accel_std = float(nc.get("accel_std_mps2", 0.0))
        self.gyro_bias = math.radians(float(nc.get("gyro_bias_dps", 0.0)))

        self.reset()

    def reset(self, yaw=0.0):
        self.yaw = float(yaw)
        self.samples = 0
        self.last = None       # (lin_acc, ang_vel, orientation)

    # ---------------------------------------------------------------- 读取
    def read(self):
        """读一帧并叠加噪声。返回 (lin_acc, ang_vel, quat_wxyz)。"""
        f = self.sensor.get_current_frame(read_gravity=True)
        acc = np.array(f["lin_acc"], dtype=np.float64).reshape(3)
        gyro = np.array(f["ang_vel"], dtype=np.float64).reshape(3)
        quat = np.array(f["orientation"], dtype=np.float64).reshape(4)

        if self.noise_enabled:
            if self.gyro_bias:
                gyro = gyro + np.array([0.0, 0.0, self.gyro_bias])
            if self.gyro_std > 0:
                gyro = gyro + np.random.normal(0.0, self.gyro_std, 3)
            if self.accel_std > 0:
                acc = acc + np.random.normal(0.0, self.accel_std, 3)

        self.last = (acc, gyro, quat)
        return self.last

    # ---------------------------------------------------------------- 积分
    def update(self, dt):
        """读一帧并把角速度 z 分量积分进偏航角。"""
        _acc, gyro, _quat = self.read()
        self.yaw = _norm_angle(self.yaw + gyro[2] * dt)
        self.samples += 1
        return self.yaw

    @property
    def ang_vel(self):
        return self.last[1] if self.last else np.zeros(3)

    @property
    def lin_acc(self):
        return self.last[0] if self.last else np.zeros(3)

    @property
    def orientation_quat(self):
        """IMU 自带的姿态四元数（wxyz）。"""
        return self.last[2] if self.last else np.array([1.0, 0.0, 0.0, 0.0])

    def error_vs(self, truth_yaw):
        """与真值偏航比较，返回角度误差（度）。"""
        return math.degrees(abs(_norm_angle(self.yaw - truth_yaw)))
