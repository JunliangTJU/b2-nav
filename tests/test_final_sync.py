"""P5 audit tests. The tiny temporary recordings require no simulator or gateway."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from scripts.demo import check_final_sync as sync


def fixture(folder):
    """Frame zero has no available call, route or control. Frame one has all three."""
    folder.mkdir(parents=True)
    (folder/'maps').mkdir()
    v = {name:[] for name in sync.LOGS}
    args = dict(tag=folder.name,scene='detour',task='u5',sim_seconds=.1,frames=2,plans=1,
                dt=1/60,fps=12,instruction='出发',ppo=dict(control_steps=1,depth_frames=1),
                forklift=dict(events=[],samples=[],start_time=None))
    (folder/'result.json').write_text(json.dumps(args))
    for i in range(1,7):
        t = i/60.
        tick = dict(sim_time=t,step=1,camera_frame=300+i,phase='observe' if i<5 else 'approach',
                    mode='ppo' if i==6 else 'stop',scan_time=t,command=[.02 if i==6 else 0.,0.],
                    measured=[0.,0.],path_id=0 if i>=5 else None,control_id=0 if i==6 else None)
        tf = dict(sim_time=t,map_pose=[0.,0.,0.],map_id=1 if i>=2 else None)
        v['ticks'].append(tick)
        v['tf'].append(tf)
        v['evaluation'].append(dict(sim_time=t,truck_phase='absent',contact_reports=0))
        v['clearance'].append(dict(sim_time=t,clearance_m=1.))
        if i in (1,6):
            v['frames'].append(dict({**tf,**tick},frame=i//5))
    np.save(folder/'maps/00001.npy',np.zeros((3,3),dtype=np.int8))
    v['maps'].append(dict(sim_time=2/60,map_id=1,stamp_s=2/60,file='maps/00001.npy',
                          width=3,height=3,known_cells=9,occupied_cells=0))
    v['paths'].append(dict(sim_time=5/60,requested_at=4/60,step=1,path_id=0,map_id=1,request_map_id=1,
                           goal=[1.,0.],path=[[0.,0.],[1.,0.]],source='NavFn'))
    v['events'].extend([dict(event='vision',sim_time=3/60,call_id=2,decision='API_ERROR',map_id=1),
                        dict(event='accept',sim_time=5/60,path_id=0,map_id=1)])
    dep = np.full((96,128),.4,dtype='<f4')
    (folder/'depth.f32').write_bytes(dep.tobytes())
    v['depth'].append(dict(sim_time=5/60,depth_id=0,depth_frame=305,shape=[96,128],offset=0,
                           valid_fraction=1.,sha256=sha256(dep.tobytes()).hexdigest()))
    v['controls'].append(dict(sim_time=.1,control_id=0,depth_id=0,depth_frame=305,depth_age_s=1/60,
        depth_valid_fraction=1.,depth_mean=.4,map_id=1,pose=[0.,0.,0.],velocity=[0.,0.],
        scan_time=.1,command=[.02,0.],plan_id=0,ranges=[1.]*36,laser_ranges=[1.]*36,
        map_ranges=[2.]*36,policy_state=[.2]*43))
    images = folder.parent.parent/'navigation'/f'{folder.name}_semantic'
    images.mkdir(parents=True)
    png = images/'rgb_303.png'
    cv2.imwrite(str(png),np.zeros((4,4,3),np.uint8))
    np.savez(png.with_suffix('.npz'),intrinsics=np.eye(3),depth=np.ones((4,4)),map_from_optical=np.eye(4))
    v['vision'].extend([
        dict(sim_time=2/60,sim_time_end=2/60,step=0,call_id=1,instruction='出发',stage='instruction',
             request={},steps=[{}],wall_s=1.),
        dict(sim_time=3/60,sim_time_end=3/60,step=1,stage='initial',wall_s=40.,call_id=2,kind='loaded',
             decision='API_ERROR',rendering_frame=303,pose=[0.,0.,0.],request=dict(image_path=str(png)),
             image_sha256=sync.digest(png),rgbd_sha256=sync.digest(png.with_suffix('.npz')))])
    for name,rows in v.items():
        (folder/f'{name}.jsonl').write_bytes(sync.encode_rows(rows))
    return args,v


def movie(path, raw, *, inverted=False, bad_depth=False):
    width,height = (1280,480) if raw else (1920,1200)
    with subprocess.Popen([sync.MEDIA/'ffmpeg','-nostdin','-v','error','-f','rawvideo','-pix_fmt','gray',
            '-s',f'{width}x{height}','-r','12','-i','-','-c:v','libx264','-threads','1','-pix_fmt','yuv420p',
            '-preset','ultrafast',path],stdin=subprocess.PIPE) as proc:
        for i in (0,1):
            data = np.zeros((height,width),np.uint8)
            a,b = (185,35) if i else (30,212)
            if inverted:
                a,b = b,a
            if raw:
                data[:,:640] = a
                data[:,640:] = b
            else:
                data[98:578,20:660]=a
                data[586:1066,20:660]=b
                data[591:783,1306:1562]=230 if bad_depth else 102
            proc.stdin.write(data.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('Test video generation failed')


class SyncTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env = patch.dict('os.environ')
        env.start()
        self.addCleanup(env.stop)
        sync.os.environ.pop('VLN_RECORDED_PROJECT_ROOT',None)
        self.folder = Path(tmp.name).resolve()/'outputs/runs/slam/sample'
        self.result,self.logs = fixture(self.folder)

    def test_delayed_call_timeout_and_depth(self):
        by_time,_ = sync.validate_samples(self.folder,self.logs,self.result)
        sync.validate_policy(self.folder,self.logs,self.result,by_time)
        sync.validate_events(self.logs,self.result,by_time)
        calls = sync.validate_calls(self.folder,self.logs,self.result,by_time)
        a,b = sync.index_frames(self.logs,self.result,calls)
        self.assertEqual((a['tick'],b['tick']),(1,6))
        self.assertIsNone(a['call_id'])
        self.assertIsNone(a['control_id'])
        self.assertIsNone(a['depth_id'])
        self.assertEqual(a['panel_call_ids'],[])
        self.assertEqual(b['panel_call_ids'],[2])
        self.assertEqual(b['new_call_ids'],[1,2])
        self.assertEqual(b['event_ids'],[1,2])
        self.assertEqual(b['depth_frame'],305)
        self.assertEqual(b['camera_frame'],306)
        self.assertEqual(calls[1]['decision'],'API_ERROR')
        self.assertTrue(b['image'].endswith('sample_semantic/rgb_303.png'))
        self.assertFalse(Path(b['image']).is_absolute())

    def test_rejects_future_map_route_and_control(self):
        for name,key,value in [('maps','sim_time',4/60),('paths','requested_at',.1),
                               ('controls','sim_time',7/60),('frames','camera_frame',0),
                               ('tf','map_id',42)]:
            with self.subTest(name=name):
                bad = deepcopy(self.logs)
                bad[name][0][key]=value
                with self.assertRaises(ValueError):
                    sync.validate_samples(self.folder,bad,self.result)

    def test_wrong_image_and_tampered_depth(self):
        by_time,_ = sync.validate_samples(self.folder,self.logs,self.result)
        self.logs['vision'][1]['request']['image_path']='/tmp/another_semantic/rgb_303.png'
        with self.assertRaises(ValueError):
            sync.validate_calls(self.folder,self.logs,self.result,by_time)
        (self.folder/'depth.f32').write_bytes(bytes(128*96*4))
        with self.assertRaises(ValueError):
            sync.validate_policy(self.folder,self.logs,self.result,by_time)

    def test_dynamic_timing(self):
        by_time,_ = sync.validate_samples(self.folder,self.logs,self.result)
        event = dict(event='brake',sim_time=.1,map_id=1,camera_frame=306,scan_time=.1)
        self.logs['events'].append(event)
        sync.validate_events(self.logs,self.result,by_time)
        event['camera_frame']+=1
        with self.assertRaises(ValueError):
            sync.validate_events(self.logs,self.result,by_time)
        event['camera_frame']-=1
        event['scan_time']+=.1
        with self.assertRaises(ValueError):
            sync.validate_events(self.logs,self.result,by_time)

    def test_station_change_holds_previous_proof_temporarily(self):
        history=[dict(step=0,stage='instruction',call_id=1,steps=[{}])]
        history.extend(dict(step=1,stage='verification',call_id=i+2,verification_ready=i==2,
                            sim_time_end=i) for i in range(3))
        self.assertEqual(sync.panel_ids(history,2,3.49),(1,[2,3,4]))
        self.assertEqual(sync.panel_ids(history,2,3.50),(2,[1]))

    def test_publish_never_overwrites_prior_artifacts(self):
        report = dict(ok=True)
        for _ in range(2):
            sync.publish(self.folder,report,b'one\n')
        with self.assertRaises(ValueError):
            sync.publish(self.folder,report,b'two\n')
        with self.assertRaises(ValueError):
            sync.publish(self.folder,dict(ok=False),b'one\n')
        self.assertEqual((self.folder/'timeline.jsonl').read_bytes(),b'one\n')
        self.assertEqual(json.loads((self.folder/'sync.json').read_text()),report)

    @unittest.skipUnless((sync.MEDIA/'ffmpeg').is_file(),'Requires local media tools')
    def test_decoded_camera_regions_and_depth(self):
        movie(self.folder/'raw.mp4',True)
        video=self.folder/'final.mp4'
        movie(video,False)
        report,timeline=sync.audit(self.folder,video)
        self.assertEqual(report['api_errors'],1)
        self.assertEqual(report['metrics']['depth_video_frames'],1)
        self.assertEqual(report['timeline_sha256'],sha256(timeline).hexdigest())
        self.assertEqual(len(timeline.splitlines()),2)
        for error in ('inverted','bad_depth'):
            bad=self.folder/(error+'.mp4')
            movie(bad,False,**{error:True})
            with self.assertRaises(ValueError):
                sync.audit(self.folder,bad)

    @patch('scripts.demo.check_final_sync.subprocess.check_output')
    def test_rejects_bad_pts_and_audio(self, probe):
        info=dict(streams=[dict(codec_type='video',width=1920,height=1200,start_pts=0,duration_ts=2,
            time_base='1/12',avg_frame_rate='12/1',nb_frames='2')],
            packets=[dict(pts=0,duration=1),dict(pts=0,duration=1)])
        probe.return_value=json.dumps(info)
        with self.assertRaisesRegex(ValueError,'时间戳'):
            sync.probe(self.folder/'bad.mp4',self.folder,2,raw=False)
        info['packets'][1]['pts']=1
        info['streams'].append(dict(codec_type='audio'))
        probe.return_value=json.dumps(info)
        with self.assertRaisesRegex(ValueError,'无声'):
            sync.probe(self.folder/'bad.mp4',self.folder,2,raw=False)
