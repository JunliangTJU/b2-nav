"""基于已知静态地图与当前观测障碍生成接近位姿，不使用目标真值。"""
import math
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image


class ApproachMap:
    def __init__(self, occupied, resolution, origin, robot_radius_m):
        self.resolution = float(resolution)
        self.origin = np.asarray(origin, dtype=float)
        if abs(self.origin[2]) > 1e-6:
            raise ValueError("当前接近位姿地图要求 origin yaw 为 0")
        self.occupied = np.asarray(occupied, dtype=bool).copy()
        self.radius = float(robot_radius_m)

    @classmethod
    def load(cls, path, robot_radius_m):
        path = Path(path)
        cfg = yaml.safe_load(path.read_text())
        gray = np.asarray(Image.open(path.parent / cfg["image"]).convert("L"))
        probability = gray / 255.0 if cfg.get("negate", 0) else (255 - gray) / 255.0
        # 未知格也不可通行；数组底行对应地图 y 最小值。
        blocked = np.flipud(probability >= cfg.get("free_thresh", 0.196))
        return cls(blocked, cfg["resolution"], cfg["origin"], robot_radius_m)

    def cell(self, xy):
        col, row = np.floor((np.asarray(xy)[:2] - self.origin[:2]) / self.resolution).astype(int)
        return int(row), int(col)

    def _inside(self, row, col):
        return 0 <= row < self.occupied.shape[0] and 0 <= col < self.occupied.shape[1]

    def add_observed_obstacles(self, cloud):
        for point in np.asarray(cloud).reshape(-1, 3):
            if np.all(np.isfinite(point)) and 0.08 < point[2] < 1.5:
                row, col = self.cell(point)
                if self._inside(row, col):
                    self.occupied[row, col] = True

    def propose(self, target_surface, robot_pose, standoff_m=0.65):
        # 多算半格，防止网格量化侵蚀安全边界；地图边界外视为障碍。
        radius = int(math.ceil(self.radius / self.resolution + 0.5))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
        blocked = cv2.dilate(self.occupied.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=1)
        free = (blocked == 0).astype(np.uint8)
        _, labels = cv2.connectedComponents(free, connectivity=4)
        start = self.cell(robot_pose[:2])
        if not self._inside(*start) or not free[start]:
            return None
        component = labels[start]
        target = np.asarray(target_surface)[:2]
        bearing = math.atan2(robot_pose[1] - target[1], robot_pose[0] - target[0])
        candidates = []
        # 仅在观察者一侧生成候选，不猜测物体背后的未观测空间。
        for delta in np.linspace(-math.pi / 3, math.pi / 3, 25):
            angle = bearing + delta
            xy = target + standoff_m * np.array([math.cos(angle), math.sin(angle)])
            row, col = self.cell(xy)
            if self._inside(row, col) and labels[row, col] == component:
                candidates.append((float(np.linalg.norm(xy - np.asarray(robot_pose)[:2])), xy))
        if not candidates:
            return None
        _, xy = min(candidates, key=lambda item: item[0])
        return {"frame_id": "map", "position": xy.tolist(),
                "yaw": math.atan2(target[1] - xy[1], target[0] - xy[0]),
                "standoff_from_surface_m": float(standoff_m),
                "connected_on_observed_map": True,
                "robot_radius_m": self.radius,
                "status": "candidate_requires_live_navigation_check"}
