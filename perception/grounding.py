"""将已校验的 VLM 像素框与轴向深度关联，输出表面位置，不使用颜色掩码或目标真值。"""
import numpy as np
from perception.rgbd import backproject


def localize_bbox(bbox_xyxy_pixels, depth, intrinsics, map_from_optical,
                  min_depth=0.1, max_depth=8.0, min_samples=30, foreground_mode=False):
    box = np.asarray(bbox_xyxy_pixels, dtype=float)
    h, w = depth.shape
    if (box.shape != (4,) or not np.all(np.isfinite(box)) or
            not (0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h)):
        raise ValueError('像素框无效或超出图像范围')
    # 取框中间 60%，减少模型边框偏差带来的背景深度。
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * 0.2, (y2 - y1) * 0.2
    left, top = int(np.ceil(x1 + dx)), int(np.ceil(y1 + dy))
    right, bottom = int(np.floor(x2 - dx)), int(np.floor(y2 - dy))
    if right <= left or bottom <= top:
        raise ValueError('有效区域太小')
    vv, uu = np.mgrid[top:bottom, left:right]
    z = depth[vv, uu]
    valid = np.isfinite(z) & (z >= min_depth) & (z <= max_depth)
    z, uu, vv = z[valid], uu[valid], vv[valid]
    if len(z) < min_samples:
        raise ValueError('有效深度不足')
    if foreground_mode:
        # Open-frame carts contain background through their rails. Select a supported
        # near-depth band above the floor, using only measured pixels and geometry.
        full_cloud = backproject(np.column_stack((uu, vv)), z, intrinsics, map_from_optical)
        elevated = (full_cloud[:, 2] > 0.07) & (full_cloud[:, 2] < 3.0)
        z, uu, vv = z[elevated], uu[elevated], vv[elevated]
        if len(z) < min_samples:
            raise ValueError('物体前景深度不足')
        order = np.argsort(z)
        sorted_z = z[order]
        required = max(min_samples, int(np.ceil(len(z) * .12)))
        chosen = None
        for first in range(len(sorted_z)):
            last = int(np.searchsorted(sorted_z, sorted_z[first] + .25, side='right'))
            if last - first >= required:
                chosen = order[first:last]
                break
        if chosen is None:
            raise ValueError('没有足够支持的前景深度层')
        z, uu, vv = z[chosen], uu[chosen], vv[chosen]
    median = float(np.median(z))
    mad = float(np.median(np.abs(z - median)))
    keep = np.abs(z - median) <= max(0.05, 3 * mad)
    if int(np.count_nonzero(keep)) < min_samples or mad > 0.25:
        raise ValueError('深度区域不稳定')
    cloud = backproject(np.column_stack((uu[keep], vv[keep])), z[keep], intrinsics, map_from_optical)
    if not np.all(np.isfinite(cloud)):
        raise ValueError('相机变换产生非有限位置')
    return {'frame_id': 'map', 'position': np.median(cloud, axis=0).tolist(),
            'position_kind': 'visible_surface', 'depth_pixel_count': len(cloud),
            'depth_mad_m': mad, 'median_depth_m': median,
            'depth_selection': 'supported_near_foreground_band' if foreground_mode else 'central_median'}
