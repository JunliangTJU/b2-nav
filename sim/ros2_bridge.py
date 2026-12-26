#!/usr/bin/env python3
"""
ROS2 接口（实施文档 §7.1 / §7.2）

把仿真里的机器人接到 ROS2 上，供 SLAM Toolbox、Nav2 使用。

话题（§7.2）：
    发布  /clock          rosgraph_msgs/Clock        仿真时钟
    发布  /scan           sensor_msgs/LaserScan      二维激光
    发布  /odom           nav_msgs/Odometry          **本项目自算的轮式里程计**
    发布  /tf             tf2_msgs/TFMessage         odom->base_link 与传感器外参
    发布  /imu/data       sensor_msgs/Imu            IMU
    订阅  /cmd_vel        geometry_msgs/Twist        速度指令

⚠️ 关于 /odom 的关键决定：
    官方示例用 IsaacComputeOdometry 直接发仿真真值位姿。本项目**不用**它 ——
    §7.1 明确要求"若初期导航使用真值定位，运行报告必须标记
    oracle_localization=true，不能与真实估计结果混报"。
    真值里程计无噪声无漂移，会让 SLAM 建图永远完美，整个 M1 验证失去意义。
    此处发布的是 sim/odometry.py 由轮子转角推算的结果，
    带着实测的 5.5% 偏航尺度误差 —— 正是要暴露给 SLAM 的问题。

坐标系（§7.1）：
    map -> odom -> base_link -> {laser_frame, camera_link, imu_link}
    map->odom 由 SLAM 发布；odom->base_link 由本模块发布。

用法：
    from sim.ros2_bridge import Ros2Bridge
    bridge = Ros2Bridge(bot, rig, odom, imu)
    while running:
        world.step()
        bridge.publish(sim_time)
    bridge.shutdown()
"""

import math
import os

import numpy as np

PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

# tf 静态外参（相对 base_link），与 configs/sensors/*.yaml 的 mount 保持一致
STATIC_TRANSFORMS = [
    # (child_frame, xyz, ypr_deg)
    ("laser_frame", (0.0, 0.0, 0.32), (0.0, 0.0, 0.0)),
    ("imu_link", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
    ("camera_link", (0.0572, 0.0, 0.0669), (0.0, -20.0, 0.0)),
]


def _quat_from_yaw(yaw):
    return (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))   # x,y,z,w


def _quat_from_rpy(roll, pitch, yaw):
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    return (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )


class Ros2Bridge:
    """把仿真机器人接到 ROS2。"""

    def __init__(self, bot, rig, odom, imu=None, node_name="jetbot_sim",
                 odom_frame="odom", base_frame="base_link",
                 odom_topic="/odom", publish_odom_tf=True, publish_static_tf=True,
                 clock_lag_s=0.0, velocity_source="ros", scan_source=None):
        import rclpy
        from geometry_msgs.msg import Twist
        from nav_msgs.msg import Odometry
        from rclpy.node import Node
        from rosgraph_msgs.msg import Clock
        from sensor_msgs.msg import Imu, LaserScan
        from tf2_msgs.msg import TFMessage

        self.bot = bot
        self.rig = rig
        self.odom = odom
        self.imu = imu
        self.odom_frame = odom_frame
        self.base_frame = base_frame
        # 融合模式下由 robot_localization 发布 odom->base_link 与 /odom，
        # 本模块只发原始轮式里程计（默认 /wheel/odom）以避免 TF 与话题冲突。
        self.odom_topic = odom_topic
        self.publish_odom_tf = publish_odom_tf
        self.publish_static_tf = publish_static_tf
        # /clock 相对 /tf 时间戳的滞后量（秒）。见 _publish_clock 的说明。
        self.clock_lag_s = float(clock_lag_s)
        self.scan_source = scan_source
        self.velocity_source = velocity_source
        self.tf_observer = None
        self._prev_pose = None
        self._prev_time = None
        self.v = 0.0
        self.w = 0.0
        self._msgs = dict(Twist=Twist, Odometry=Odometry, Clock=Clock,
                          Imu=Imu, LaserScan=LaserScan, TFMessage=TFMessage)

        if not rclpy.ok():
            rclpy.init()
        self.rclpy = rclpy
        self.node = Node(node_name)
        self._lock = None

        self.pub_clock = self.node.create_publisher(Clock, "/clock", 10)
        self.pub_scan = self.node.create_publisher(LaserScan, "/scan", 10)
        self.pub_odom = self.node.create_publisher(Odometry, odom_topic, 10)
        self.pub_tf = self.node.create_publisher(TFMessage, "/tf", 10)
        self.pub_imu = (self.node.create_publisher(Imu, "/imu/data", 10)
                        if imu is not None else None)

        self.sub_cmd = self.node.create_subscription(
            Twist, "/cmd_vel", self._on_cmd_vel, 10)
        self.motion_enabled = True
        self.last_cmd = (0.0, 0.0)

        self._statics_sent = False
        self.counters = {"clock": 0, "scan": 0, "odom": 0, "imu": 0, "cmd": 0}

    # ---------------------------------------------------------------- 回调
    def _on_cmd_vel(self, msg):
        if getattr(self, "velocity_source", "ros") != "ros":
            return
        if not self.motion_enabled:
            self.bot.stop()
            return
        self.last_cmd = (float(msg.linear.x), float(msg.angular.z))
        self.counters["cmd"] += 1
        self.bot.drive(self.last_cmd[0], self.last_cmd[1])

    def apply_velocity(self, v, w, source):
        """Apply a command only from the selected controller, through the stop gate."""
        if source != self.velocity_source:
            raise ValueError("Velocity controller does not own this bridge")
        if not (math.isfinite(v) and math.isfinite(w)):
            raise ValueError("Nonfinite velocity command")
        if not self.motion_enabled:
            self.last_cmd = (0.0, 0.0)
            self.bot.stop()
            return
        self.last_cmd = (float(v), float(w))
        self.counters["cmd"] += 1
        self.bot.drive(*self.last_cmd)

    def set_motion_enabled(self, enabled):
        """停止后拒绝迟到的速度指令；新任务需显式重新启用。"""
        self.motion_enabled = bool(enabled)
        if not enabled:
            self.last_cmd = (0.0, 0.0)
            self.bot.stop()

    def spin_once(self):
        """处理一次 ROS2 回调（非阻塞）。"""
        self.rclpy.spin_once(self.node, timeout_sec=0.0)

    # ---------------------------------------------------------------- 发布
    def _publish_clock(self, sim_time):
        """发布 /clock。

        ⚠️ 时钟**必须略微落后**于 /tf 的时间戳（clock_lag_s），不能完全同步。

        Nav2 等节点查 TF 时会带 transform_tolerance（默认 0.3 s）向前看，
        即查 `now() + tolerance`。如果 /clock 与 /tf 用同一个 sim_time 发，
        最新的 TF 恰好只到 now()，`now()+tolerance` 就永远查不到，报
        ExtrapolationException；Nav2 的代价地图因此拿不到机器人位姿，
        表现为"controller_server 找不到 odom->base_link"、退化成原地打转。
        实测：`[now()]` 成功、`[now()+0.3]` 失败，latest data 正好等于 now()。

        真实系统里时钟天然落后于最新传感器数据，所以有余量；仿真里必须显式造出来。
        """
        Clock = self._msgs["Clock"]
        t = sim_time - float(getattr(self, "clock_lag_s", 0.0))
        if t < 0.0:
            t = 0.0
        m = Clock()
        m.clock.sec = int(t)
        m.clock.nanosec = int((t - int(t)) * 1e9)
        self.pub_clock.publish(m)
        self.counters["clock"] += 1

    def _publish_odom(self, sim_time):
        Odometry = self._msgs["Odometry"]
        m = Odometry()
        m.header.stamp = self._stamp(sim_time)
        m.header.frame_id = self.odom_frame
        m.child_frame_id = self.base_frame

        m.pose.pose.position.x = float(self.odom.x)
        m.pose.pose.position.y = float(self.odom.y)
        qx, qy, qz, qw = _quat_from_yaw(self.odom.yaw)
        m.pose.pose.orientation.x = qx
        m.pose.pose.orientation.y = qy
        m.pose.pose.orientation.z = qz
        m.pose.pose.orientation.w = qw

        # 协方差必须按实测误差填写。全 0 在 robot_localization 里表示
        # "极度确信"，会让 EKF 几乎完全采信带偏差的轮式里程计，融合名存实亡。
        # 取值依据 scripts/verify_odometry.py 的实测：
        #   直行 1 m 位置误差 0.0017 m；转弯 4 m 路程偏航累积偏差 0.26 m / 21.5°
        m.pose.covariance[0] = 0.01 ** 2      # x  (m²)
        m.pose.covariance[7] = 0.01 ** 2      # y
        m.pose.covariance[35] = 0.05 ** 2     # yaw (rad²) —— 偏差主要在这里
        m.twist.covariance[0] = 0.02 ** 2     # vx
        m.twist.covariance[35] = 0.05 ** 2    # vyaw

        # 速度由相邻两帧位姿差分得到。robot_localization 用 twist 做预测步，
        # 留零会让 EKF 退化成纯观测修正，融合效果大打折扣。
        m.twist.twist.linear.x = float(self.v)
        m.twist.twist.angular.z = float(self.w)

        self.pub_odom.publish(m)
        self.counters["odom"] += 1

    def _stamp(self, sim_time):
        from builtin_interfaces.msg import Time

        t = Time()
        t.sec = int(sim_time)
        t.nanosec = int((sim_time - int(sim_time)) * 1e9)
        return t

    def _publish_tf(self, sim_time):
        TFMessage = self._msgs["TFMessage"]
        from geometry_msgs.msg import TransformStamped

        msg = TFMessage()
        stamp = self._stamp(sim_time)

        # odom -> base_link（由本项目里程计给出，不是真值）
        # 融合模式下此项交给 robot_localization，本模块不重复发布
        odom_tf = TransformStamped()
        odom_tf.header.stamp = stamp
        odom_tf.header.frame_id = self.odom_frame
        odom_tf.child_frame_id = self.base_frame
        odom_tf.transform.translation.x = float(self.odom.x)
        odom_tf.transform.translation.y = float(self.odom.y)
        qx, qy, qz, qw = _quat_from_yaw(self.odom.yaw)
        odom_tf.transform.rotation.x = qx
        odom_tf.transform.rotation.y = qy
        odom_tf.transform.rotation.z = qz
        odom_tf.transform.rotation.w = qw
        if self.publish_odom_tf:
            msg.transforms.append(odom_tf)

        # base_link -> 各传感器（静态外参，随 /tf 一同发布便于 SLAM 使用）
        for child, xyz, ypr in (STATIC_TRANSFORMS if self.publish_static_tf else []):
            t = TransformStamped()
            t.header.stamp = stamp
            t.header.frame_id = self.base_frame
            t.child_frame_id = child
            t.transform.translation.x = float(xyz[0])
            t.transform.translation.y = float(xyz[1])
            t.transform.translation.z = float(xyz[2])
            qx, qy, qz, qw = _quat_from_rpy(*[math.radians(a) for a in ypr])
            t.transform.rotation.x = qx
            t.transform.rotation.y = qy
            t.transform.rotation.z = qz
            t.transform.rotation.w = qw
            msg.transforms.append(t)

        self.pub_tf.publish(msg)
        # Optional in-process consumer of the very same odometry TF message.
        # This is not simulator truth: it avoids DDS self-discovery races while
        # external Nav2 consumers still receive the normal ROS publication.
        if self.tf_observer is not None:
            self.tf_observer(msg)

    def _publish_scan(self, sim_time, acc=None):
        """发布 /scan。

        激光单帧只含约 60° 的一段扫描（10Hz 旋转，一帧约 1/6 圈），
        必须跨帧累积才能得到完整一周 —— 与 verify_sensors.py 同样的处理。
        """
        if self.rig is None or self.rig.lidar is None:
            return
        frame = self.scan_source(sim_time) if self.scan_source else self.rig.get_scan()
        if not frame:
            return
        r = frame.get("range")
        az = frame.get("azimuth")
        if r is None or az is None or not len(r):
            return

        r = np.asarray(r, dtype=np.float64).reshape(-1)
        az = np.asarray(az, dtype=np.float64).reshape(-1)

        # 累积到 0.5° 分箱
        if not hasattr(self, "_scan_acc"):
            self._scan_acc = {}
            self._scan_t0 = None
        for a, d in zip(az, r):
            if not np.isfinite(d) or d <= 0:
                continue
            k = int(round(math.degrees(a) * 2)) % 720
            if k not in self._scan_acc or d < self._scan_acc[k]:
                self._scan_acc[k] = float(d)

        # ⚠️ 必须按激光周期发布并**清空**累积器。
        # 只累积不清空的话，机器人一移动，累积的就是"历史所有位置的并集"，
        # 对 SLAM 是完全错误的数据；而跟着物理步频发布则会重复发同一圈。
        spec0 = self.rig.cfg_lidar["lidar"]["spec"]
        period = 1.0 / float(spec0["scan_rate_hz"])
        if self._scan_t0 is None:
            self._scan_t0 = sim_time
        if self.scan_source is None and (sim_time - self._scan_t0) < period:
            return
        self._scan_t0 = sim_time

        if len(self._scan_acc) < 360:
            return

        LaserScan = self._msgs["LaserScan"]
        m = LaserScan()
        m.header.stamp = self._stamp(sim_time)
        m.header.frame_id = "laser_frame"
        m.angle_min = 0.0
        m.angle_max = 2.0 * math.pi
        m.angle_increment = 2.0 * math.pi / 720.0
        spec = self.rig.cfg_lidar["lidar"]["spec"]
        m.range_min = float(spec["near_range_m"])
        m.range_max = float(spec["far_range_m"])
        m.time_increment = 0.0
        m.scan_time = 1.0 / float(spec["scan_rate_hz"])
        m.ranges = [float(self._scan_acc.get(k, float("inf")))
                    for k in range(720)]
        m.intensities = []
        self.pub_scan.publish(m)
        self.counters["scan"] += 1
        self._scan_acc.clear()             # 本轮结束，清空以便累积下一圈

    def _publish_imu(self, sim_time):
        if self.pub_imu is None:
            return
        Imu = self._msgs["Imu"]
        acc = self.imu.lin_acc
        gyro = self.imu.ang_vel
        qx, qy, qz, qw = self.imu.orientation_quat

        m = Imu()
        m.header.stamp = self._stamp(sim_time)
        m.header.frame_id = "imu_link"
        m.linear_acceleration.x = float(acc[0])
        m.linear_acceleration.y = float(acc[1])
        m.linear_acceleration.z = float(acc[2])
        m.angular_velocity.x = float(gyro[0])
        m.angular_velocity.y = float(gyro[1])
        m.angular_velocity.z = float(gyro[2])
        m.orientation.x = float(qx)
        m.orientation.y = float(qy)
        m.orientation.z = float(qz)
        m.orientation.w = float(qw)
        # ⚠️ 不能置 -1：ROS 惯例中 -1 表示"该字段无数据"，
        # robot_localization 会据此**整个忽略 IMU**。
        # 必须按实测给真实协方差（scripts/verify_imu.py 实测角位移误差 0.7~1.5%）。
        m.orientation_covariance[0] = 0.01 ** 2
        m.orientation_covariance[4] = 0.01 ** 2
        m.orientation_covariance[8] = 0.02 ** 2      # yaw
        m.angular_velocity_covariance[0] = 0.01 ** 2
        m.angular_velocity_covariance[4] = 0.01 ** 2
        m.angular_velocity_covariance[8] = 0.01 ** 2  # vyaw —— 陀螺最可信的量
        m.linear_acceleration_covariance[0] = 0.1 ** 2
        m.linear_acceleration_covariance[4] = 0.1 ** 2
        m.linear_acceleration_covariance[8] = 0.1 ** 2
        self.pub_imu.publish(m)
        self.counters["imu"] += 1

    # ---------------------------------------------------------------- 主入口
    def publish(self, sim_time):
        """每步调用：处理回调并发布全部话题。"""
        self.spin_once()
        self._update_velocity(sim_time)
        self._publish_clock(sim_time)
        self._publish_odom(sim_time)
        self._publish_tf(sim_time)
        self._publish_imu(sim_time)
        self._publish_scan(sim_time)

    def _update_velocity(self, sim_time):
        """由里程计位姿差分求线速度与角速度（机体系）。"""
        if self._prev_pose is not None:
            dt = sim_time - self._prev_time
            if dt > 1e-6:
                dx = self.odom.x - self._prev_pose[0]
                dy = self.odom.y - self._prev_pose[1]
                dyaw = self.odom.yaw - self._prev_pose[2]
                while dyaw > math.pi:
                    dyaw -= 2 * math.pi
                while dyaw < -math.pi:
                    dyaw += 2 * math.pi
                # 线速度取位移在车头方向上的投影，倒车时为负
                self.v = (dx * math.cos(self.odom.yaw) +
                          dy * math.sin(self.odom.yaw)) / dt
                self.w = dyaw / dt
        self._prev_pose = (self.odom.x, self.odom.y, self.odom.yaw)
        self._prev_time = sim_time

    def shutdown(self):
        try:
            self.node.destroy_node()
            if self.rclpy.ok():
                self.rclpy.shutdown()
        except Exception:  # noqa: BLE001
            pass
