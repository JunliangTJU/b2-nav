"""Record live SLAM Toolbox maps and map→odom corrections in simulation time.

Create OnlineSlam after Ros2Bridge. Call update once after each bridge.publish.
Only this process's ROS messages and the wheel pose enter the recording.
"""
import json
import math
from pathlib import Path

import numpy as np


def _stamp(header):
    return header.stamp.sec + header.stamp.nanosec * 1e-9


def _yaw(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y),
                      q.w*q.w + q.x*q.x - q.y*q.y - q.z*q.z)


def map_from_odom(correction, odom):
    """Apply planar map→odom TF to the current odom-frame wheel pose."""
    x, y, angle = correction
    dx, dy, yaw = odom
    c, s = math.cos(angle), math.sin(angle)
    return [x + c * dx - s * dy, y + s * dx + c * dy,
            math.atan2(math.sin(angle + yaw), math.cos(angle + yaw))]


class _SlamLog:
    """The snapshot time is when the map became available to this client."""
    def __init__(self, run_dir):
        self.root = Path(run_dir)
        (self.root / 'maps').mkdir(parents=True, exist_ok=True)
        self.maps_file = (self.root / 'maps.jsonl').open('x', encoding='utf8', buffering=1)
        self.tf_file = (self.root / 'tf.jsonl').open('x', encoding='utf8', buffering=1)
        self.last_map = self.grid = self.map_id = None
        self.tf = self.tf_stamp = self.tf_received = None
        self.force_tf_loss = False
        self.now = 0.
        self.received = 0

    def _on_map(self, msg):
        self.received += 1
        info = msg.info
        if (msg.header.frame_id.lstrip('/') != 'map' or not info.width or not info.height
                or len(msg.data) != info.width * info.height or not info.resolution > 0):
            return
        origin = info.origin
        grid = np.asarray(msg.data, dtype=np.int8).reshape(info.height, info.width)
        version = (self.map_id or 0) + 1
        file = f'maps/{version:05d}.npy'
        # ROS rows start at the bottom. Leave flipping to the renderer.
        np.save(self.root / file, grid, allow_pickle=False)
        known = int(np.count_nonzero(grid >= 0))
        record = dict(map_id=version, sim_time=self.now, stamp_s=_stamp(msg.header),
                      origin=[origin.position.x, origin.position.y, _yaw(origin.orientation)],
                      resolution=info.resolution, width=info.width, height=info.height,
                      file=file, known_cells=known, known_m2=known * info.resolution**2,
                      occupied_cells=int(np.count_nonzero(grid >= 50)))
        self.maps_file.write(json.dumps(record, allow_nan=False) + '\n')
        self.grid, self.last_map, self.map_id = grid, record, version

    def _on_tf(self, msg):
        self.received += 1
        for t in msg.transforms:
            if (self.force_tf_loss or t.header.frame_id.lstrip('/') != 'map'
                    or t.child_frame_id.lstrip('/') != 'odom'):
                continue
            stamp = _stamp(t.header)
            if self.tf_stamp is not None and stamp < self.tf_stamp:
                continue
            p, q = t.transform.translation, t.transform.rotation
            if (not all(map(math.isfinite, (p.x, p.y, q.x, q.y, q.z, q.w)))
                    or q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w < 1e-12):
                continue
            self.tf = [p.x, p.y, _yaw(q)]
            self.tf_stamp, self.tf_received = stamp, self.now

    def _sample(self, odom_pose):
        # SLAM Toolbox can post-date TF by transform_timeout. A transform is
        # first usable at receipt, and cannot prolong its lifetime that way.
        if self.force_tf_loss:
            self.tf = self.tf_stamp = self.tf_received = None
        age = None
        if self.tf is not None:
            age = self.now - min(self.tf_received, self.tf_stamp)
        status = 'ok'
        if self.force_tf_loss:
            status = 'forced_loss'
        elif self.tf is None:
            status = 'waiting_tf'
        # This rig receives /tf continuously, but its scan timestamp can
        # trail by 0.5–0.8 s. Check both receive gaps and delayed source data.
        elif self.now-self.tf_received > .60 or age >= 1.0 or self.tf_stamp > self.now + 0.6:
            status = 'stale'
        pose = None
        if status == 'ok' and self.last_map is not None:
            pose = map_from_odom(self.tf, odom_pose)
        state = dict(map_id=self.map_id, map_pose=pose, map_to_odom=self.tf,
                     map_age_s=self.now - self.last_map['sim_time'] if self.last_map else None,
                     tf_stamp_s=self.tf_stamp, tf_received_s=self.tf_received,
                     tf_age_s=age, tf_status=status)
        self.tf_file.write(json.dumps(dict(sim_time=self.now, odom_pose=list(odom_pose), **state),
                                      allow_nan=False) + '\n')
        return state

    def close(self):
        self.maps_file.close()
        self.tf_file.close()


class OnlineSlam(_SlamLog):
    """Non-blocking subscriptions alongside the Isaac ROS bridge."""
    def __init__(self, run_dir):
        from nav_msgs.msg import OccupancyGrid
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
        from tf2_msgs.msg import TFMessage

        super().__init__(run_dir)
        self.node = Node('online_slam_watcher')
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        qos = QoSProfile(depth=1, reliability=QoSReliabilityPolicy.RELIABLE,
                         durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
        self.node.create_subscription(OccupancyGrid, '/map', self._on_map, qos)
        self.node.create_subscription(TFMessage, '/tf', self._on_tf, 100)

    def update(self, sim_time, odom_pose):
        self.now = float(sim_time)
        # /tf contains both the bridge at every step and the external SLAM
        # broadcaster. One spin per step alone would steadily fall behind.
        for _ in range(24):
            previous = self.received
            self.executor.spin_once(timeout_sec=0.)
            if self.received == previous:
                break
        return self._sample(tuple(map(float, odom_pose)))

    def close(self):
        super().close()
        self.executor.shutdown()
        self.node.destroy_node()
