#!/usr/bin/env python3
"""Headless U0/U1 SLAM run. The scene is only used for physical setup and filming."""
import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
FPS = 12


def setup_world(app, scene_name, stack, *, contacts=None, omit_target=False, mission=False, swap=False,
                control='normal', shuttle=False):
    if shuttle and (not mission or scene_name!='revisit' or control!='normal' or omit_target):
        raise ValueError('Forklift shuttle requires a normal revisit mission')
    import omni.timeline
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.utils.stage import add_reference_to_stage
    from sim.warehouse_layout import create_warehouse_layout
    from sim.robot_factory import RobotFactory
    from sim.mission_forklift import MissionForklift
    from sim.sensor_setup import SensorRig
    from sim.demo_camera import make_camera
    from sim.offscreen import verify_streams

    mf = yaml.safe_load((ROOT/'configs/runtime_manifest.yaml').read_text())
    asset = mf['assets']['scenes']['warehouse_'+scene_name]
    cfg = yaml.safe_load((ROOT/asset['config']).read_text())
    if control!='normal':
        from sim.mission_controls import prepare_scene, make_truck
        cfg=prepare_scene(cfg,control,enclose=True)
    if swap:
        carts = [prop for prop in cfg['warehouse_props'] if prop['category']=='dolly']
        a,b = carts
        a['position'],b['position'] = b['position'],a['position']
    if omit_target:  # Scene-side negative control only
        cfg['warehouse_props'] = [item for item in cfg['warehouse_props']
                                  if item['id'] != cfg['validation']['revisit_target_id']]
    for field in ('validation','active_search'):
        cfg.pop(field, None)
    sc = cfg['scene']
    sc.pop('map', None)
    root = mf['simulation']['asset_root']
    world = World(stage_units_in_meters=1.)
    add_reference_to_stage(root+asset['path'], '/World/Environment')
    bot = RobotFactory.load(world, spawn_translate=sc['spawn'])
    records = create_warehouse_layout(omni.usd.get_context().get_stage(), cfg, root)
    # The truck is present at its parking spot. U1 has no mission events.
    truck = (MissionForklift(cfg['forklift_crossing'], root, sc['floor_z'],shuttle=shuttle) if control=='normal'
             else make_truck(cfg,root,sc['floor_z'],control))
    if control=='sealed':
        truck.data['perimeter']=[item for item in records if item['id'].startswith('perimeter_')]
        truck.data['barrier']=next(item for item in records if item['id']=='control_side_barrier')
    stack.callback(truck.close)
    if contacts is not None:
        contacts.attach(omni.usd.get_context().get_stage(), stack)
    world.reset()
    rig = SensorRig.attach(with_camera=True, with_lidar=True, with_imu=False, sim_app=app,
                           world=world, camera_mount=sc['camera_mount'])
    omni.timeline.get_timeline_interface().play()
    rig.update(steps=150, sim_app=app)
    yaw = math.radians(sc['initial_yaw_deg'])
    bot.art.set_world_pose(position=np.array(sc['spawn']),
                           orientation=np.array([math.cos(yaw/2),0.,0.,math.sin(yaw/2)]))
    bot.stop()
    rig.update(steps=70, sim_app=app)
    cam = make_camera('/World/U1Follow', *camera_pose(bot.pose()), hfov_deg=80)
    verify_streams(app, rig, cam)
    if mission:
        return world, bot, rig, cam, truck
    return world, bot, rig, cam


def camera_pose(pose):
    x, y, yaw = pose
    forward = np.array([math.cos(yaw),math.sin(yaw),0.])
    xyz = np.array([x,y,0.])
    return xyz - 1.65*forward + [0.,0.,1.68], xyz + .82*forward + [0.,0.,.17]


def shutdown_slam(proc):
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGINT)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def start_slam(folder, stack, *, full_scan=False, match_turns=False, motion_samples=False):
    # At semantic stops request scan matching even during a pure rotation.
    # A distance gate can otherwise leave wheel yaw uncorrected until departure.
    motion_gate = ('-p minimum_travel_distance:=0.0 -p minimum_travel_heading:=0.0 '
                   '-p minimum_time_interval:=0.18 ' if match_turns else
                   '-p minimum_travel_distance:=0.14 -p minimum_travel_heading:=0.16 ')
    # Avoid voting a passing vehicle into the static map on every stationary
    # scan. Preserve scan matching for short moves and turns. Traffic and PPO
    # still receive all live scans, including while braking.
    if motion_samples:
        motion_gate = ('-p minimum_travel_distance:=0.025 -p minimum_travel_heading:=0.045 '
                       '-p minimum_time_interval:=0.18 ')
    # Use the project's ROS environment outside Kit, with a quicker map cadence for replay.
    log = stack.enter_context((folder/'slam.log').open('wb'))
    proc = subprocess.Popen(['bash', '-c', 'source scripts/ros_subprocess.bash && '
        'exec ros2 run slam_toolbox async_slam_toolbox_node --ros-args '
        '--params-file configs/navigation/slam_toolbox.yaml -p use_sim_time:=true '
        '-p map_update_interval:=0.4 ' + motion_gate +
        '-p min_laser_range:=0.05 -p scan_queue_size:=1' +
        (' -p min_pass_through:=0' if full_scan else '')], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
        start_new_session=True)
    stack.callback(shutdown_slam, proc)
    return proc


def finish_video(proc):
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError('Camera encoding failed')


def capture(app, folder, result, test_loss):
    from sim.demo_camera import move_camera
    from sim.odometry import WheelOdometry
    from sim.ros2_bridge import Ros2Bridge
    from navigation.slam_probe import MappingDrive
    from navigation.online_slam import OnlineSlam
    with ExitStack() as stack:
        world, bot, rig, cam = setup_world(app, result['scene'], stack)
        odom = WheelOdometry(bot)
        odom.reset()
        odom.update()
        bridge = Ros2Bridge(bot, rig, odom, velocity_source='probe')
        stack.callback(bridge.shutdown)
        drive = MappingDrive()
        bridge.node.create_subscription(bridge._msgs['LaserScan'], '/scan', drive.laser, 5)
        slam = OnlineSlam(folder)
        stack.callback(slam.close)
        proc = start_slam(folder, stack)
        encoder = subprocess.Popen([str(ROOT/'.runtime/media/bin/ffmpeg'), '-nostdin', '-v','error',
            '-f','rawvideo','-pix_fmt','rgb24','-s','1280x480','-framerate',str(FPS),'-i','-',
            '-an','-c:v','libx264','-threads','4','-preset','veryfast','-pix_fmt','yuv420p',
            '-crf','17','-movflags','+faststart',str(folder/'raw.mp4')],stdin=subprocess.PIPE)
        stack.callback(finish_video, encoder)
        stack.callback(bot.stop)
        frames = stack.enter_context((folder/'frames.jsonl').open('w'))
        evaluation = stack.enter_context((folder/'evaluation.jsonl').open('w'))
        dt = world.get_physics_dt()
        phase = None
        loss_start = None
        nframes = 0
        print('[u1] Recording from local origin, waiting for /map and map -> odom', flush=True)
        for i in range(1, round(70/dt)+1):
            if proc.poll() is not None:
                raise RuntimeError('SLAM exited. Check slam.log')
            now = dt*i
            # Only the camera and independent evaluation use the simulator pose.
            move_camera(cam, *camera_pose(bot.pose()))
            rig.update(steps=1, sim_app=app)
            odom.update()
            bridge.publish(now)
            if test_loss and drive.phase == 'outbound' and odom.x > 1.0 and loss_start is None:
                loss_start = now
            slam.force_tf_loss = loss_start is not None and now-loss_start < .85
            state = slam.update(now, list(odom.pose))
            cmd = drive.step(now, state)
            bot.drive(*cmd)
            if phase != drive.phase or i % 180 == 0:
                phase = drive.phase
                print('[u1]', round(now,2), phase, 'map', state['map_id'], 'tf',state.get('tf_status'),
                      'odom', np.round(odom.pose,2), 'front', drive.front, drive.interlock, flush=True)
                frames.flush()
            if nframes/FPS <= now-dt+1e-7:
                rgb = np.concatenate([rig.get_rgb(), cam.get_rgb()], axis=1)
                if rgb.shape != (480,1280,3) or rgb.dtype != np.uint8:
                    raise RuntimeError('Missing camera frame')
                encoder.stdin.write(rgb.tobytes())
                record = dict(state, sim_time=now, frame=nframes, phase=drive.phase,
                              command=cmd, odom_pose=list(odom.pose), scan_time=drive.scan_time,
                              scan_xy=drive.points, interlock=drive.interlock,
                              tf_loss_test=slam.force_tf_loss)
                frames.write(json.dumps(record, allow_nan=False)+'\n')
                evaluation.write(json.dumps(dict(sim_time=now, position=list(bot.pose())))+'\n')
                nframes += 1
            if now > 12 and drive.phase == 'scan':
                raise RuntimeError('No valid map, TF or laser within 12 s. Check slam.log')
            if drive.finished_at is not None and now-drive.finished_at >= 1.4:
                break
        result.update(frames=nframes, sim_seconds=now, sensors=bridge.counters,
                      path_m=odom.path_length, final_status=state, tf_loss_at=loss_start)
        if drive.phase != 'finish' or state['map_pose'] is None:
            raise RuntimeError('Incomplete return or localization lost')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('scene', choices=['revisit','detour'])
    p.add_argument('tag')
    p.add_argument('--test-tf-loss',action='store_true')
    args = p.parse_args()
    if not re.fullmatch('[a-zA-Z0-9_-]+',args.tag):
        p.error('Invalid tag')
    folder = ROOT/'outputs/runs/slam'/args.tag
    folder.mkdir(parents=True, exist_ok=False)
    result = dict(ok=False, headless=True, scene=args.scene, fps=FPS, tag=args.tag,
                  mode='online_slam', motion='slam_out_and_back_with_laser_stop',
                  map_source='slam_toolbox /map', odom_initial=[0,0,0],
                  inputs=['/scan','/tf','/odom','/clock'], domain=os.environ['ROS_DOMAIN_ID'])
    app = None
    start = time.monotonic()
    try:
        from isaacsim.simulation_app import SimulationApp
        from sim.offscreen import simulation_config, suspend_viewport
        app = SimulationApp(simulation_config(True))
        suspend_viewport()
        capture(app, folder, result, args.test_tf_loss)
        result['ok'] = True
    except Exception as exc:
        import traceback
        traceback.print_exc()
        result['error'] = repr(exc)
        raise
    finally:
        result['wall_s'] = time.monotonic()-start
        (folder/'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        print('[u1] RESULT',args.tag,result['ok'],result.get('error',''), flush=True)
        if app:
            app.close()


if __name__ == '__main__':
    main()
