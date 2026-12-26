"""Single-observation route evidence from a static map, LaserScan and axial depth.

All positions are metres in the map frame. The caller owns sensor freshness,
temporal persistence, robot footprint inflation and the decision to replan.
"""
import math

import cv2
import numpy as np

from perception.rgbd import backproject


# Laser installation relative to base_link, as used by the PPO scan sectors.
_LASER_Y = -.0058
_RANGE_M = 6.
_STATIC_MARGIN_M = .12
_MIN_HEIGHT_M = .035  # Keep the thin forks below the .20 m laser plane.
_MAX_HEIGHT_M = .72   # Include the camera mast, ignore overhead storage.


def _laser(pose, scan):
    x, y, yaw = pose
    origin = np.array([x - math.sin(yaw) * _LASER_Y, y + math.cos(yaw) * _LASER_Y])
    ranges = np.asarray(scan.ranges, dtype=float).reshape(-1)
    start = yaw + float(scan.angle_min)
    step = float(scan.angle_increment)
    if not math.isfinite(start) or not math.isfinite(step) or not step:
        raise ValueError('Invalid LaserScan angles')
    # The bridge emits +inf for missing bins. They are not free-space rays.
    valid = (np.isfinite(ranges) & (ranges > 0) & (ranges >= scan.range_min)
             & (ranges <= scan.range_max))
    return origin, start, step, np.where(valid, ranges, np.nan)


def _image(depth):
    image = np.asarray(depth)
    if image.ndim == 3 and image.shape[-1] == 1:
        image = image[:, :, 0]
    if image.ndim != 2:
        raise ValueError('Expected an HxW axial depth image')
    return image


def _depth_points(depth, intrinsics, transform):
    image = _image(depth)
    stride = max(1, min(image.shape) // 240)
    sampled = image[::stride, ::stride]
    v, u = np.nonzero(np.isfinite(sampled) & (sampled > 0) & (sampled <= _RANGE_M))
    cloud = backproject(np.column_stack((u, v)) * stride, sampled[v, u], intrinsics, transform)
    keep = (cloud[:, 2] >= _MIN_HEIGHT_M) & (cloud[:, 2] <= _MAX_HEIGHT_M)
    return cloud[keep, :2]


def _residuals(grid, pose, xy, clearance, min_hits):
    """Keep measured centroids of supported free-map cells, never their inflated edges."""
    distance = np.linalg.norm(xy - np.asarray(pose[:2]), axis=1)
    xy = xy[(distance > grid.radius) & (distance <= _RANGE_M)]
    col, row = np.floor((xy - grid.origin[:2]) / grid.resolution).astype(int).T
    h, w = grid.occupied.shape
    inside = (col >= 0) & (col < w) & (row >= 0) & (row < h)
    col, row = col[inside], row[inside]
    free = clearance[row, col] > _STATIC_MARGIN_M
    xy = xy[inside][free]
    if not len(xy):
        return []
    _, labels, counts = np.unique(row[free] * w + col[free], return_inverse=True, return_counts=True)
    means = np.column_stack([np.bincount(labels, weights=axis) / counts for axis in xy.T])
    return means[counts >= min_hits].tolist()


def observed_obstacles(grid, pose, scan, depth, intrinsics, map_from_optical, *, scan_pose=None):
    """Find returns inside previously free cells. A single scan cannot establish motion."""
    clearance = cv2.distanceTransform((~grid.occupied).astype(np.uint8), cv2.DIST_L2, 5)
    clearance *= grid.resolution
    result = {'depth': [], 'scan': []}
    if depth is not None:
        xy = _depth_points(depth, intrinsics, map_from_optical)
        result['depth'] = _residuals(grid, pose, xy, clearance, min_hits=2)
    if scan is not None:
        origin, start, step, ranges = _laser(pose if scan_pose is None else scan_pose, scan)
        rays = np.flatnonzero(np.isfinite(ranges) & (ranges <= _RANGE_M))
        bearings = start + step * rays
        xy = origin + ranges[rays, None] * np.column_stack((np.cos(bearings), np.sin(bearings)))
        result['scan'] = _residuals(grid, pose, xy, clearance, min_hits=1)
    return result


def _laser_evidence(points, pose, scan):
    origin, start, step, ranges = _laser(pose, scan)
    delta = points - origin
    distances = np.linalg.norm(delta, axis=1)
    bearings = np.arctan2(delta[:, 1], delta[:, 0])
    # Round relative to the nearest revolution, including the seam of a full scan.
    angle = ((bearings - start) * np.sign(step) + .5 * abs(step)) % math.tau - .5 * abs(step)
    index = np.rint(angle / abs(step)).astype(int)
    miss = np.abs(angle - index * abs(step)) * distances
    covered = ((index >= 0) & (index < len(ranges)) & (miss <= .045)
               & (distances >= scan.range_min))
    gap = np.full(len(points), np.nan)
    gap[covered] = ranges[index[covered]] - distances[covered]
    return gap > .15, np.abs(gap) <= .10


def _depth_evidence(points, image, intrinsics, transform, height):
    # Invert the rigid camera transform. Compare axial Z, not Euclidean range.
    transform = np.asarray(transform)
    xyz = np.column_stack((points, np.full(len(points), height)))
    optical = (xyz - transform[:3, 3]) @ transform[:3, :3]
    z = optical[:, 2]
    pixels = optical @ np.asarray(intrinsics).T
    uv = np.rint(pixels[:, :2] / np.where(z > 0, z, 1.)[:, None]).astype(int)
    u, v = uv.T
    covered = ((z > 0) & (u >= 0) & (u < image.shape[1]) & (v >= 0) & (v < image.shape[0]))
    reading = np.full(len(points), np.nan)
    reading[covered] = image[v[covered], u[covered]]
    valid = np.isfinite(reading) & (reading > 0)
    # A low ray may hit the floor soon after crossing the former obstacle.
    margin = np.minimum(.075, .03 * z)
    gap = reading - z
    return valid & (gap > margin), valid & (np.abs(gap) <= margin)


def observed_clear(points, pose, scan, depth, intrinsics, map_from_optical, *, scan_pose=None):
    """Require direct new free-space rays across the old footprint with no fresh hits."""
    xy = np.asarray(points, dtype=float)
    if xy.size == 0:
        xy = xy.reshape(0, 2)
    if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
        raise ValueError('Invalid historical route points')
    count = len(xy)
    laser_free, laser_hit, depth_free, depth_hit = np.zeros((4, count), dtype=bool)
    if scan is not None and count:
        laser_free, laser_hit = _laser_evidence(xy, pose if scan_pose is None else scan_pose, scan)
    if depth is not None and count:
        image = _image(depth)
        # Thin forks can fall between projected pixel rows. Probe the low band
        # at two heights so a laser passing over a fork cannot erase the hit.
        low, fork_hit = _depth_evidence(xy, image, intrinsics, map_from_optical, .04)
        upper, top_hit = _depth_evidence(xy, image, intrinsics, map_from_optical, .06)
        high, body_hit = _depth_evidence(xy, image, intrinsics, map_from_optical, .20)
        depth_free = low & upper & high
        depth_hit = fork_hit | top_hit | body_hit
    hit = laser_hit | depth_hit
    free = (laser_free | depth_free) & ~hit
    clear_points = int(free.sum())
    fraction = clear_points / count if count else 0.
    return dict(clear=bool(fraction >= .85 and not hit.any()), points=count,
                scan_clear=int(laser_free.sum()), depth_clear=int(depth_free.sum()),
                scan_hits=int(laser_hit.sum()), depth_hits=int(depth_hit.sum()),
                clear_points=clear_points, hit_points=int(hit.sum()), clear_fraction=fraction)
