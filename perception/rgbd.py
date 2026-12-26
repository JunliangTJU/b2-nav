"""颜色区域检测与 RGB-D 反投影；不读取仿真 stage、目标配置或真值。"""
import math

import cv2
import numpy as np


def optical_to_map(base_pose, mount, base_z=0.0):
    """返回 map_from_optical；光学系 X右/Y下/Z前，车体系 X前/Y左/Z上。"""
    x, y, yaw = base_pose
    if float(mount.get("roll_deg", 0.0)) != 0:
        raise ValueError("当前安装模型不支持 roll")
    pitch, cyaw = map(math.radians, (mount.get("pitch_deg", 0.0), mount.get("yaw_deg", 0.0)))
    fwd = np.array([math.cos(pitch) * math.cos(cyaw), math.cos(pitch) * math.sin(cyaw), math.sin(pitch)])
    left = np.array([-math.sin(cyaw), math.cos(cyaw), 0.0])
    up = np.cross(fwd, left)
    body = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
    result = np.eye(4)
    result[:3, :3] = body @ np.column_stack((-left, -up, fwd))
    result[:3, 3] = np.array([x, y, base_z]) + body @ np.asarray(mount["translate"])
    return result


def backproject(uv, depth, intrinsics, map_from_optical):
    """depth 为到图像平面的轴向距离（米），不是射线欧氏距离。"""
    uv = np.asarray(uv, dtype=float).reshape(-1, 2)
    depth = np.asarray(depth, dtype=float).reshape(-1)
    k, t = np.asarray(intrinsics), np.asarray(map_from_optical)
    if len(uv) != len(depth) or not np.all(np.isfinite(depth)) or np.any(depth <= 0):
        raise ValueError("无效深度或像素数量不匹配")
    rays = np.column_stack((uv, np.ones(len(uv)))) @ np.linalg.inv(k).T
    points = rays * depth[:, None]
    return points @ t[:3, :3].T + t[:3, 3]


def detect_and_localize(rgb, depth, intrinsics, map_from_optical, config):
    if rgb is None or depth is None or rgb.shape[:2] != depth.shape:
        raise ValueError("RGB 与深度缺失或尺寸不一致")
    hsv = cv2.cvtColor(np.asarray(rgb[:, :, :3], dtype=np.uint8), cv2.COLOR_RGB2HSV)
    results = []
    for color, intervals in config["colors"].items():
        mask = np.zeros(depth.shape, np.uint8)
        for lo, hi in intervals:
            mask |= cv2.inRange(hsv, (lo, config["min_saturation"], config["min_value"]), (hi, 255, 255))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for label in range(1, n):
            x, y, w, h, area = [int(v) for v in stats[label]]
            if area < config["min_component_pixels"]:
                continue
            component = (labels == label).astype(np.uint8)
            # 去掉轮廓处 RGB/深度混合像素，避免背景污染。
            inner = cv2.erode(component, np.ones((3, 3), np.uint8)).astype(bool)
            valid = inner & np.isfinite(depth) & (depth >= config["min_depth_m"]) & (depth <= config["max_depth_m"])
            vv, uu = np.where(valid)
            if len(uu) < config["min_depth_pixels"]:
                continue
            z = depth[vv, uu]
            median = float(np.median(z))
            mad = float(np.median(abs(z - median)))
            keep = abs(z - median) <= max(0.05, 3 * mad)
            uu, vv, z = uu[keep], vv[keep], z[keep]
            if len(z) < config["min_depth_pixels"]:
                continue
            cloud = backproject(np.column_stack((uu, vv)), z, intrinsics, map_from_optical)
            position = np.median(cloud, axis=0)
            height_range = config.get("marker_height_range_m")
            if height_range and not height_range[0] <= position[2] <= height_range[1]:
                continue
            results.append({"category": "colored_marker", "attributes": {"color": color},
                            "bbox_xywh": [x, y, w, h], "pixel_count": area,
                            "depth_pixel_count": len(z), "median_depth_m": median,
                            "depth_mad_m": mad, "frame_id": "map",
                            "position": position.tolist(),
                            "position_kind": "visible_surface", "cloud": cloud})
    return results
