#!/usr/bin/env python3
"""Headless U2–U5. Scene setup, camera follow and independent logging stay here."""
import argparse
from contextlib import ExitStack
import json
import math
import os
import re
import subprocess
import time
import traceback
import numpy as np
from run_online_slam import (ROOT, FPS, camera_pose, finish_video, setup_world,
                             shutdown_slam, start_slam)

WEIGHTS = ROOT/'outputs/training/jetbot_ppo/v3_2700_temporal_deploy/exported/policy.pt'
INSTRUCTION = '先找到停在叉车旁边的那辆蓝色运输小车，靠近停下。'


MISSIONS = {
    'revisit': '先找到停在叉车旁边的那辆蓝色运输小车，靠近停下。然后去货架另一侧，找到单独放在地上的紫色料箱，在旁边停一下。最后回到刚才那辆蓝色小车旁停好。',
    'detour': '先到入口右边装着纸箱的木托盘旁停下。再去对面货架尽头，找到上下叠放的两个紫色料箱，在旁边停一下。最后回到入口左边的空木托盘旁停好。'
}


def truck_profile(args):
    # The distance gate and same-run parking memory also work with a single crossing.
    if not args.shuttle:
        return False
    return 'moving' if args.moving_pass else 'close' if args.close_stop else True


def incremental_controller(args):
    if args.moving_pass:
        from navigation.moving_pass import CrossingTrialDrive, MovingPassDrive
        return CrossingTrialDrive if args.crossing_trial else MovingPassDrive
    if args.close_stop:
        from navigation.close_stop import CloseStopDrive, OneWayDrive
        return CloseStopDrive if args.shuttle else OneWayDrive
    if args.shuttle:
        from navigation.shuttle_drive import ShuttleDrive
        return ShuttleDrive
    from navigation.incremental_drive import IncrementalDrive
    return IncrementalDrive


def capture(app, folder, result, args):
    from sim.demo_camera import move_camera
    from sim.odometry import WheelOdometry
    from sim.ros2_bridge import Ros2Bridge
    from sim.online_score import ContactRecorder
    from navigation.online_slam import OnlineSlam
    from navigation.online_navfn import OnlineNavFn
    from navigation.online_policy import OnlinePolicy
    from navigation.online_drive import OnlineDrive
    with ExitStack() as stack:
        contacts = ContactRecorder()
        multi = args.task in ('u4','u5')
        world, bot, rig, cam, truck = setup_world(app, result['scene'], stack, contacts=contacts,
                                 omit_target=args.omit_target, mission=True, swap=args.swap,control=args.control,
                                 shuttle=truck_profile(args))
        if multi:
            result['forklift'] = truck.data
        odom = WheelOdometry(bot)
        odom.reset()
        odom.update()
        from sim.full_scan import FullScan, TimedScan
        lidar = TimedScan(rig.lidar) if multi else FullScan(rig.lidar)
        if multi:
            result["laser_freshness"]=lidar.stats
        stack.callback(lidar.close)
        bridge = Ros2Bridge(bot, rig, odom, velocity_source='online', scan_source=lidar)
        stack.callback(bridge.shutdown)
        policy = OnlinePolicy(folder, WEIGHTS, rig)
        stack.callback(policy.close)
        bridge.node.create_subscription(bridge._msgs['LaserScan'],'/scan',policy.laser,5)
        slam = OnlineSlam(folder)
        stack.callback(slam.close)
        if args.task=='u3':
            from navigation.online_vision import OnlineVision
            from navigation.online_search import SearchDrive
            vision = OnlineVision(args.tag,folder,rig.get_intrinsics(),rig.cfg_camera['camera']['mount'])
            stack.callback(vision.close)
        if multi:
            from navigation.mission_vision import MissionVision
            from navigation.mission_drive import MissionDrive
            vision = MissionVision(args.tag,folder,rig.get_intrinsics(),rig.cfg_camera['camera']['mount'],
                                   result['instruction'],close_stop=args.close_stop)
            stack.callback(vision.close)
        proc = start_slam(folder,stack,full_scan=True,match_turns=args.task!='u2',
                          motion_samples=args.moving_pass)
        nav = OnlineNavFn(ROOT,folder,stack,shutdown_slam)
        if multi:
            if args.incremental:
                controller=incremental_controller(args)
                drive=controller(nav,policy,folder,stack,vision,rig,args.budget,args.max_views,
                                 instruction=result['instruction'])
            elif args.panorama:
                from navigation.panorama_drive import PanoramaDrive
                drive = PanoramaDrive(nav,policy,folder,stack,vision,rig,args.budget,args.max_views,
                                      instruction=result['instruction'])
            else:
                drive = MissionDrive(nav,policy,folder,stack,vision,rig,args.budget,args.max_views)
        elif args.task=='u3':
            drive = SearchDrive(nav,policy,folder,stack,vision,rig,args.budget,args.max_views)
        else:
            drive = OnlineDrive(nav,policy,folder,stack,expire_once=args.expire_once)
        encoder = subprocess.Popen([str(ROOT/'.runtime/media/bin/ffmpeg'),'-nostdin','-v','error',
            '-f','rawvideo','-pix_fmt','rgb24','-s','1280x480','-framerate',str(FPS),'-i','-',
            '-an','-c:v','libx264','-threads','4','-preset','veryfast','-pix_fmt','yuv420p',
            '-crf','17','-movflags','+faststart',str(folder/'raw.mp4')],stdin=subprocess.PIPE)
        stack.callback(finish_video,encoder)
        stack.callback(bot.stop)
        frames = stack.enter_context((folder/'frames.jsonl').open('x',buffering=1))
        ticks = stack.enter_context((folder/'ticks.jsonl').open('x',buffering=1))
        evaluation = stack.enter_context((folder/'evaluation.jsonl').open('x',buffering=1))
        dt = world.get_physics_dt()
        nframes = 0
        contacts.active = True
        result.update(ppo=policy.stats, contact_pairs=contacts.pairs, ground=contacts.support,
                      contact_bodies=contacts.bodies,dt=dt)
        for i in range(1,round(args.seconds/dt)+1):
            if proc.poll() is not None:
                raise RuntimeError('SLAM exited. Check slam.log')
            now = dt*i
            if multi and not args.stationary:
                valid_plan = drive.path is not None and (result['scene']=='revisit' or drive.phase=='approach')
                truck.advance(now,step=drive.step_index,robot=bot.pose(),has_plan=valid_plan)
            move_camera(cam,*camera_pose(bot.pose()))
            rig.update(steps=1,sim_app=app)
            odom.update()
            bridge.publish(now)
            state = slam.update(now,list(odom.pose))
            vel = [bridge.v,bridge.w]
            cmd, trace = drive.step(now,state,slam.grid,slam.last_map,vel)
            bridge.apply_velocity(*cmd,source='online')
            render_id = int(rig.camera.get_current_frame(clone=False)['rendering_frame'])
            tick = dict(sim_time=now,phase=drive.phase,command=cmd,measured=vel,scan_time=policy.scan_time,
                        camera_frame=render_id,path_id=drive.path_id,**trace)
            if multi:
                truck.observe(now,bot.pose(),cmd)
                tick.update(step=drive.step_index,dynamic=drive.dynamic,hazard=drive.hazard)
                if getattr(drive,"bin_active",False):
                    tick["bin_progress_deg"]=drive.bin_progress_deg
            ticks.write(json.dumps(tick,allow_nan=False)+'\n')
            evaluation.write(json.dumps(dict(sim_time=now,position=list(bot.pose()),truck=None if truck.last_pose is None else list(truck.last_pose),truck_phase=truck.phase,contact_reports=sum(contacts.pairs.values())))+'\n')
            if i%120==0:
                print('[tick]',round(now,2),drive.phase,nav.phase,'map',state['map_id'],
                      'pose',np.round(state['map_pose'] or [],2),'cmd',np.round(cmd,2),
                      'front',policy.front,policy.depth_front,trace,flush=True)
            if nframes/FPS <= now-dt+1e-7:
                rgb = np.concatenate([rig.get_rgb(),cam.get_rgb()],axis=1)
                if rgb.shape!=(480,1280,3) or rgb.dtype!=np.uint8:
                    raise RuntimeError('Missing camera frame')
                encoder.stdin.write(rgb.tobytes())
                record = dict(state,frame=nframes,odom_pose=list(odom.pose),scan_xy=policy.points,
                    reason=drive.reason,candidates=drive.candidates,target=drive.target,
                    goal=drive.goal,**tick)
                frames.write(json.dumps(record,allow_nan=False,ensure_ascii=False)+'\n')
                nframes += 1
            if drive.finished_at is not None and now-drive.finished_at>=1.45:
                break
            if now>15 and drive.phase=='scan':
                raise RuntimeError('No safe startup: inspect SLAM, NavFn and footprint')
        result.update(frames=nframes,sim_seconds=now,sensors=bridge.counters,path_m=odom.path_length,
                      final_status=state,phase=drive.phase,reason=drive.reason,plans=drive.count,
                      contact_reports=sum(contacts.pairs.values()))
        if drive.phase!='finish':
            result['error'] = drive.reason if drive.phase=='failed' else 'simulation_timeout'
        result['ok'] = drive.phase=='finish' and state['map_pose'] is not None


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('task',choices=['u2','u3','u4','u5'])
    p.add_argument('tag')
    p.add_argument('--scene',choices=list(MISSIONS),default='revisit')
    p.add_argument('--samples',type=int,choices=[1,2,4],default=4)
    p.add_argument('--control',choices=['normal','absent','sealed','temporary'],default='normal')
    p.add_argument('--swap', action='store_true')
    p.add_argument('--stationary', action='store_true',help='Control only, leave truck parked')
    p.add_argument('--expire-once',action='store_true')
    p.add_argument('--omit-target',action='store_true')
    p.add_argument('--budget',type=int,default=20)
    p.add_argument('--max-views',type=int,default=0,help='Limit distinct search stops, including entry')
    p.add_argument('--seconds',type=float)
    p.add_argument('--panorama',action='store_true',help='Demo 1 未找到首站时使用异步环视和地图选点')
    p.add_argument('--incremental',action='store_true')
    p.add_argument('--shuttle',action='store_true')
    p.add_argument('--moving-pass', action='store_true')
    p.add_argument('--crossing-trial', action='store_true',help='复现实测运动交会的观测点和近停配置')
    p.add_argument('--close-stop', action='store_true',help='三站停车复核上限 50 厘米，默认单程，搭配 --shuttle 则短驻留往复')
    args = p.parse_args(argv)
    if args.crossing_trial and not args.moving_pass:
        p.error('--crossing-trial requires --moving-pass')
    if args.moving_pass and not (args.close_stop and args.shuttle):
        p.error('--moving-pass requires --shuttle --close-stop')
    if (args.shuttle or args.close_stop) and not args.incremental:
        p.error('往复或近停实验需要增量环视模式')
    prefix = 'inc_shuttle_' if args.shuttle else 'inc_oneway_' if args.close_stop else 'inc_revisit_'
    if args.incremental and (args.task!='u5' or args.scene!='revisit' or args.panorama
            or args.stationary or args.swap or args.control!='normal'
            or not args.tag.startswith(prefix)):
        p.error('增量环视实验使用独立 Demo 1 动态任务标签')
    if args.panorama and (args.task!='u5' or args.scene!='revisit' or not args.tag.startswith('pano_revisit_')):
        p.error('环视实验仅用于独立标签的 Demo 1 动态任务')
    if not re.fullmatch('[A-Za-z0-9_-]+',args.tag):
        p.error('Invalid tag')
    if args.budget<1 or args.max_views<0 or (args.seconds is not None and args.seconds<=0):
        p.error('Invalid episode limit')
    if args.task=='u2' and (args.omit_target or args.max_views) or args.task=='u3' and args.expire_once:
        p.error('Option not applicable to task')
    multi = args.task in ('u4','u5')
    if args.control!='normal' and (args.task!='u5' or args.scene!='detour' or args.stationary):
        p.error('These scene controls require u5 --scene detour')
    if multi and (args.expire_once or args.omit_target) or args.swap and (not multi or args.scene!='revisit'):
        p.error('Unsupported control')
    args.seconds = args.seconds or (330 if multi else 70 if args.task=='u2' else 180)
    return args


def main():
    args = parse_args()
    multi = args.task in ('u4','u5')
    folder = ROOT/'outputs/runs/slam'/args.tag
    folder.mkdir(parents=True,exist_ok=False)
    result = dict(ok=False,headless=True,scene=args.scene if multi else 'detour' if args.task=='u2' else 'revisit',
        fps=FPS,tag=args.tag,task=args.task,domain=os.environ['ROS_DOMAIN_ID'],
        instruction=MISSIONS[args.scene] if multi else INSTRUCTION if args.task=='u3' else '在本局已知空地选择短程目标，停车后返回起点。',
        args=vars(args),map_source='slam_toolbox /map',odom_initial=[0,0,0],planner='NavFn',
        inputs=['/scan','/tf','/odom','/clock','RGB-D'])
    app = None
    start = time.monotonic()
    try:
        from isaacsim.simulation_app import SimulationApp
        from sim.offscreen import simulation_config, suspend_viewport
        config=simulation_config(True)
        config.update(samples_per_pixel_per_frame=args.samples)
        app = SimulationApp(config)
        suspend_viewport()
        capture(app,folder,result,args)
    except Exception as exc:
        traceback.print_exc()
        result['error'] = type(exc).__name__
        raise
    finally:
        result['wall_s'] = time.monotonic()-start
        (folder/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
        print('[online] RESULT',args.tag,result['ok'],result.get('error',''),flush=True)
        if app:
            app.close()

if __name__=='__main__':
    main()
