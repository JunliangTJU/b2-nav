#!/usr/bin/env python3
"""受控颜色目标的真实 RGB-D 定位验收；相机专用 headless 允许 orchestrator。

检测只接收图像/深度/内参/轮式里程计与安装参数；目标真值仅用于建场景和事后评测。
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene-config", default="configs/scenes/warehouse_semantic.yaml")
    parser.add_argument("--tag", default="semantic_baseline")
    parser.add_argument("--surface-tolerance", type=float, default=0.15)
    args = parser.parse_args()
    if not math.isfinite(args.surface_tolerance) or args.surface_tolerance <= 0:
        parser.error("定位误差容差必须为有限正数")
    output = ROOT / "outputs/runs/semantic" / args.tag
    output.mkdir(parents=True, exist_ok=True)
    scene_cfg = yaml.safe_load((ROOT / args.scene_config).read_text())
    detector_cfg = yaml.safe_load((ROOT / "configs/perception/color_baseline.yaml").read_text())
    manifest = yaml.safe_load((ROOT / "configs/runtime_manifest.yaml").read_text())
    from isaacsim.simulation_app import SimulationApp
    app = SimulationApp({"headless": True})
    result = {"ok": False, "detector": "controlled_color_marker_baseline",
              "localization_mode": "configured_initial_pose_and_wheel_odometry",
              "surface_tolerance_m": args.surface_tolerance, "frames": []}
    try:
        import cv2
        import omni.replicator.core as rep
        import omni.timeline
        import omni.usd
        from isaacsim.core.api import World
        from isaacsim.core.utils.stage import add_reference_to_stage
        from sim.robot_factory import RobotFactory
        from sim.sensor_setup import SensorRig
        from sim.odometry import WheelOdometry
        from sim.semantic_targets import create_semantic_targets
        from perception.rgbd import optical_to_map, detect_and_localize, backproject
        from perception.approach import ApproachMap

        scene = scene_cfg["scene"]
        world = World(stage_units_in_meters=1.0)
        asset = manifest["assets"]["scenes"][scene["asset_scene"]]
        add_reference_to_stage(manifest["simulation"]["asset_root"] + asset["path"], "/World/Environment")
        bot = RobotFactory.load(world, spawn_translate=scene["spawn"])
        targets = create_semantic_targets(omni.usd.get_context().get_stage(), scene_cfg)
        world.reset()
        # 仅初始化为配置中已知出生朝向。之后按实际轮关节积分，不读取真值定位。
        rp, _ = bot.art.get_world_pose()
        yaw = math.radians(scene["initial_yaw_deg"])
        bot.art.set_world_pose(position=rp, orientation=np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]))
        rig = SensorRig.attach(with_camera=True, with_lidar=False, with_imu=False, sim_app=app, world=world)
        if rig.camera is None:
            raise RuntimeError("相机挂载失败")
        omni.timeline.get_timeline_interface().play()
        for _ in range(180):
            app.update()
        odom = WheelOdometry(bot)
        odom.reset(scene["spawn"][0], scene["spawn"][1], yaw)
        odom.update()

        def step(omega=0.0):
            bot.drive(0.0, omega)
            # 这里不加载激光。此调用禁止用于相机+RTX 激光的导航进程。
            rep.orchestrator.step(rt_subframes=4)
            odom.update()

        for index in range(3):
            if index:
                desired = yaw + math.radians(12 if index == 1 else -12)
                for _ in range(300):
                    error = math.atan2(math.sin(desired - odom.yaw), math.cos(desired - odom.yaw))
                    if abs(error) < 0.01:
                        break
                    step(math.copysign(0.3, error))
                else:
                    raise RuntimeError("机器人旋转验证未达到目标角度")
            for _ in range(12):
                step()
            rgb, depth = rig.get_rgb(), rig.get_depth()
            if rgb is None or depth is None or not rgb.size:
                raise RuntimeError("RGB-D 没有真实帧")
            # 相机静止采样并复制同一次渲染产品，避免运动帧的外参时间错配。
            rgb, depth = rgb.copy(), depth.copy()
            k = rig.get_intrinsics()
            transform = optical_to_map(odom.pose, rig.cfg_camera["camera"]["mount"], scene["floor_z"])
            detections = detect_and_localize(rgb, depth, k, transform, detector_cfg)
            grid = ApproachMap.load(ROOT / "outputs/maps/wh_map.yaml", detector_cfg["approach"]["robot_radius_m"])
            vv, uu = np.mgrid[0:depth.shape[0]:4, 0:depth.shape[1]:4]
            z = depth[vv, uu]
            valid = np.isfinite(z) & (z > 0.1) & (z < 8)
            cloud = backproject(np.column_stack((uu[valid], vv[valid])), z[valid], k, transform)
            grid.add_observed_obstacles(cloud)
            annotated = rgb.copy()
            for observation_index, observation in enumerate(detections):
                observation.pop("cloud")
                observation["observation_id"] = f"frame_{index}_candidate_{observation_index}"
                observation["approach"] = grid.propose(observation["position"], odom.pose, detector_cfg["approach"]["standoff_m"])
                x, y, w, h = observation["bbox_xywh"]
                cv2.rectangle(annotated, (x, y), (x + w, y + h), (255, 255, 255), 2)
                cv2.putText(annotated, observation["attributes"]["color"], (x, max(15, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            # 真值到此才进入评测，未提供给检测/定位/接近位姿生成函数。
            checks = []
            for target in targets:
                matched = [d for d in detections if d["attributes"]["color"] == target["color"]]
                check = {"entity_id": target["entity_id"], "candidate_count": len(matched), "ok": False}
                if len(matched) == 1:
                    p = np.asarray(matched[0]["position"])
                    center, half = np.asarray(target["center"]), np.asarray(target["size"]) / 2
                    closest = np.clip(p, center - half, center + half)
                    outside = float(np.linalg.norm(p - closest))
                    inside_surface = float(np.min(half - abs(p - center))) if outside == 0 else 0
                    check.update(surface_error_m=max(outside, inside_surface), center_error_m=float(np.linalg.norm(p - center)),
                                 approach_available=matched[0]["approach"] is not None)
                    check["ok"] = check["surface_error_m"] <= args.surface_tolerance and check["approach_available"]
                checks.append(check)
            cv2.imwrite(str(output / f"rgb_{index}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(output / f"detections_{index}.png"), cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))
            np.savez_compressed(output / f"observation_{index}.npz", rgb=rgb, depth=depth, intrinsics=k, map_from_optical=transform)
            frame = {"index": index, "sim_time": float(world.current_time), "odom_pose": list(odom.pose), "detections": detections, "checks": checks}
            result["frames"].append(frame)
            print("[semantic]", json.dumps({"frame": index, "checks": checks}, ensure_ascii=False), flush=True)
        result["ok"] = all(c["ok"] for frame in result["frames"] for c in frame["checks"])
        bot.stop()
    except Exception as exc:
        result["error"] = str(exc)
        raise
    finally:
        (output / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
        print(f"[semantic] ok={result['ok']} → {output / 'result.json'}", flush=True)
        app.close()
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
