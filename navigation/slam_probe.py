"""Short SLAM motion probe using local poses and scans. No layout or waypoint inputs."""
import math
import numpy as np


class MappingDrive:
    def __init__(self):
        self.phase = 'scan'
        self.scan_time = None
        self.front = None
        self.points = []
        self.ready_since = None
        self.finished_at = None
        self.interlock = 'startup'

    def laser(self, msg):
        ranges = np.asarray(msg.ranges)
        a = msg.angle_min + msg.angle_increment * np.arange(len(ranges))
        valid = (np.isfinite(ranges) & (ranges > msg.range_min) & (ranges <= msg.range_max))
        if valid.sum() < 100:
            return
        x, y = ranges[valid]*np.cos(a[valid]), ranges[valid]*np.sin(a[valid])
        self.scan_time = msg.header.stamp.sec + msg.header.stamp.nanosec*1e-9
        ahead = x[(x > 0.) & (np.abs(y) < .34)]
        self.front = float(ahead.min()) if len(ahead) else None
        self.points = np.stack([x[::3], y[::3]], axis=1).round(3).tolist()

    def step(self, now, status):
        stop = (0., 0.)
        if status.get('map_pose') is None:
            self.interlock = 'localization'
        elif self.scan_time is None or not 0 <= now-self.scan_time <= .35:
            self.interlock = 'laser'
        else:
            self.interlock = None
        if self.interlock:
            self.ready_since = None
            return stop
        if self.ready_since is None:
            self.ready_since = now
        if now-self.ready_since < .35:
            return stop
        x, y, yaw = status['map_pose']
        distance = math.hypot(x,y)
        if self.phase == 'scan':
            self.phase = 'outbound'
        if self.phase == 'outbound':
            if distance >= 7.7 or (self.front is not None and self.front < 1.05):
                self.phase = 'turn'
                return stop
            # Keep the initial local axis using the corrected heading and cross-track error.
            heading = math.atan2(-y, .85)
            return .38, min(.45, max(-.45, 1.7*(heading-yaw)))
        if self.phase == 'turn':
            angle = math.atan2(-y, -x)-yaw
            delta = math.atan2(math.sin(angle), math.cos(angle))
            if abs(delta) > .08:
                if abs(delta) > 2.8:
                    delta = abs(delta)
                return 0., min(.65, max(-.65, delta*2.5))
            self.phase = 'inbound'
            self.ready_since = now
            return stop
        if self.phase == 'inbound':
            if distance < .11:
                self.phase = 'finish'
                self.finished_at = now
            elif self.front is not None and self.front < .50:
                self.interlock = 'obstacle'
            else:
                error = math.atan2(-y,-x)-yaw
                delta = math.atan2(math.sin(error), math.cos(error))
                speed = min(.38, distance*1.15) if abs(delta) < .6 else 0.
                return speed, min(.58, max(-.58, delta*2.5))
        return stop
