"""Validate the camera and lidar before enabling motion without an operator viewport."""

import numpy as np


def verify_streams(app, rig, third_camera=None):
    """Wait for the recording camera, and reject missing RGB, depth or scan data."""
    cameras = [("RGB", rig.camera)]
    if third_camera is not None:
        cameras.append(("第三视角", third_camera))
    for _ in range(6):
        rig.update(steps=10, sim_app=app)
        missing = []
        for name, camera in cameras:
            rgb = camera.get_rgb() if camera is not None else None
            if rgb is None or rgb.ndim != 3 or rgb.shape[-1] != 3 or not rgb.size or not np.ptp(rgb):
                missing.append(name)
        depth = rig.get_depth()
        if depth is None or not np.any(np.isfinite(depth) & (depth > 0)):
            missing.append("深度")
        ranges, angles = rig.scan_ranges() if rig.lidar is not None else (None, None)
        if (ranges is None or angles is None or ranges.size != angles.size
                or not np.any(np.isfinite(ranges) & (ranges > 0))):
            missing.append("RTX 激光")
        if not missing:
            return
    raise RuntimeError("无窗口渲染未取得有效数据：" + "、".join(missing) + "。请用窗口模式复查。")


def simulation_config(headless, with_camera=True):
    """Use the configured camera profile. Keep lidar-only runs lightweight."""
    config = {"headless": headless}
    if with_camera:
        # The default 4.5 real-time renderer gives severely speckled warehouse
        # images on this card, even with the UI enabled. Preserve sensor resolution.
        config.update(renderer="PathTracing", samples_per_pixel_per_frame=4,
                      max_bounces=2, denoiser=True)
    if headless:
        config.update(hide_ui=True, multi_gpu=False, width=320, height=240)
    return config


def suspend_viewport():
    """Keep the viewport object needed by PhysX UI, without rendering its view."""
    from omni.kit.viewport.utility import get_active_viewport
    viewport = get_active_viewport()
    if viewport is not None:
        viewport.updates_enabled = False
