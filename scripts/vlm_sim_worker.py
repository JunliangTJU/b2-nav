#!/usr/bin/env python3
"""共存验收用静止机器人、真实 RGB-D + RTX 激光进程；不用 Replicator step。"""
import argparse
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def atomic_json(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False))
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', required=True)
    args = parser.parse_args()
    output = Path(args.run_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    from isaacsim.simulation_app import SimulationApp
    app = SimulationApp({'headless': False})
    bot = None
    try:
        import omni.timeline
        import omni.usd
        from PIL import Image
        from isaacsim.core.api import World
        from isaacsim.core.utils.stage import add_reference_to_stage
        from sim.odometry import WheelOdometry
        from perception.rgbd import optical_to_map
        from sim.robot_factory import RobotFactory
        from sim.sensor_setup import SensorRig
        from sim.semantic_targets import create_semantic_targets
        mf = yaml.safe_load((ROOT / 'configs/runtime_manifest.yaml').read_text())
        cfg = yaml.safe_load((ROOT / 'configs/scenes/warehouse_semantic.yaml').read_text())
        sc = cfg['scene']
        world = World(stage_units_in_meters=1.0)
        add_reference_to_stage(mf['simulation']['asset_root'] + mf['assets']['scenes'][sc['asset_scene']]['path'], '/World/Environment')
        bot = RobotFactory.load(world, spawn_translate=sc['spawn'])
        create_semantic_targets(omni.usd.get_context().get_stage(), cfg)
        world.reset()
        p, _ = bot.art.get_world_pose()
        yaw = math.radians(sc['initial_yaw_deg'])
        bot.art.set_world_pose(position=p, orientation=np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]))
        rig = SensorRig.attach(with_camera=True, with_lidar=True, with_imu=False, sim_app=app, world=world)
        if rig.camera is None or rig.lidar is None:
            raise RuntimeError('RGB-D 或 RTX 激光挂载失败')
        omni.timeline.get_timeline_interface().play()
        odom = WheelOdometry(bot)
        odom.reset(sc["spawn"][0], sc["spawn"][1], yaw)
        frames = 0
        started = time.monotonic()
        last_status = 0
        last_capture = None
        while not (output / 'stop').exists() and time.monotonic() - started < 600:
            bot.stop()
            app.update()
            odom.update()
            frames += 1
            now = time.monotonic()
            frame = rig.camera.get_current_frame()
            rgb, depth = frame.get('rgba'), frame.get('distance_to_image_plane')
            scan = rig.get_scan() or {}
            ranges, _ = rig.scan_ranges()
            ranges = np.asarray(ranges) if ranges is not None else np.array([])
            rgb_ok = rgb is not None and rgb.size > 0
            depth_ok = depth is not None and bool(np.any(np.isfinite(depth) & (depth > 0)))
            lidar_count = int(np.count_nonzero(np.isfinite(ranges) & (ranges > 0)))
            if now - last_status >= 0.5:
                atomic_json(output / 'sim_status.json', {
                    'ready': bool(rgb_ok and depth_ok and lidar_count), 'wall_monotonic': now,
                    'steps': frames, 'sim_time': float(world.current_time),
                    'rendering_frame': int(frame.get('rendering_frame', 0)),
                    'lidar_returns': lidar_count, 'lidar_rendering_frame': int(scan.get('rendering_frame', 0)),
                    'rgb_ok': rgb_ok, 'depth_ok': depth_ok})
                last_status = now
            request = output / 'capture_request.json'
            if request.exists() and rgb_ok and depth_ok:
                nonce = json.loads(request.read_text())['nonce']
                if nonce != last_capture:
                    path = output / f'capture_{nonce}.png'
                    Image.fromarray(rgb[:, :, :3].copy()).save(path)
                    observation_path = output / f'capture_{nonce}.npz'
                    transform = optical_to_map(odom.pose, rig.cfg_camera['camera']['mount'], sc['floor_z'])
                    np.savez_compressed(observation_path, rgb=rgb[:, :, :3].copy(), depth=depth.copy(),
                                        intrinsics=rig.get_intrinsics(), map_from_optical=transform,
                                        robot_pose=np.asarray(odom.pose))
                    atomic_json(output / 'capture_response.json', {
                        'observation_path': str(observation_path),
                        'nonce': nonce, 'image_path': str(path), 'width': int(rgb.shape[1]),
                        'height': int(rgb.shape[0]), 'rendering_frame': int(frame['rendering_frame']),
                        'rendering_time': float(frame['rendering_time'])})
                    last_capture = nonce
    except Exception as exc:
        atomic_json(output / 'sim_error.json', {'error': str(exc)})
        raise
    finally:
        if bot:
            bot.stop()
        app.close()


if __name__ == '__main__':
    main()
