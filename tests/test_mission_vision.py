"""三站本局记忆与异物排除的合成相机测试。无网络、仿真或历史图像。"""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from navigation.mission_vision import MissionVision, bin_zoom
from perception.rgbd import optical_to_map
from scripts.demo.replay_mission_vision import replay_row


REVISIT = '先找到停在叉车旁边的那辆蓝色运输小车，靠近停下。然后去货架另一侧，找到单独放在地上的紫色料箱，在旁边停一下。最后回到刚才那辆蓝色小车旁停好。'
DETOUR = '先到入口右边装着纸箱的木托盘旁停下。再去对面货架尽头，找到上下叠放的两个紫色料箱，在旁边停一下。最后回到入口左边的空木托盘旁停好。'


def spec(category, color, desc, **kw):
    return dict(action='approach_and_stop',target_category=category,target_color=color,
                target_description=desc,**kw)


class MissionVisionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.mount = {'translate':[0.,0.,.75]}
        self.k = np.array([[100.,0.,100.],[0.,100.,50.],[0.,0.,1.]])
        self.n = 0

        def infer(payload, timeout):
            obj = self.boxes if 'image_path' in payload else dict(steps=self.steps)
            return dict(text=json.dumps(obj),backend='api',model='unit-test')

        for ctx in [patch.dict(os.environ, VLN_U3_TAG='example', VLN_U3_TIMEOUT='60',
                               VLN_U3_ENDPOINT='http://127.0.0.1:8888', VLN_GATEWAY_TOKEN='test_only'),
                    patch('navigation.online_vision.RUNS', self.root),
                    patch('navigation.online_vision.InferenceClient.infer',side_effect=infer),
                    patch('perception.approach.ApproachMap.load',side_effect=AssertionError)]:
            ctx.start()
            self.addCleanup(ctx.stop)

    def start(self, instruction):
        self.v = MissionVision('example',self.root,self.k,self.mount,instruction)
        self.addCleanup(self.v.close)
        self.assertEqual(self.v.step,1)
        with self.assertRaises(ValueError):
            self.v.advance()

    def view(self, verify=False, x=0.):
        self.n += 1
        row = self.v.observe(self.n*.5,[x,0.,0.],self.rgb,self.depth,verify,rendering_frame=self.n)
        self.assertTrue(replay_row(row,self.v.output,self.mount))
        self.assertEqual(row['step'],self.v.step)
        return row

    def draw(self):
        self.rgb = np.zeros((125,250,3),np.uint8)
        self.depth = np.zeros((125,250),np.float32)
        if self.v.kind in ('single','stack'):
            self.rgb[93:121,20:60]=self.rgb[60:121,140:180]=[170,10,200]
            self.depth[93:121,20:60]=self.depth[60:121,140:180]=1.
            self.boxes = dict(single=[[80,744,240,968]], stack=[[560,480,720,968]])
        elif self.v.kind in ('loaded','empty'):
            self.rgb[109:121,20:60]=self.rgb[35:121,140:180]=[190,150,100]
            self.depth[109:121,20:60]=self.depth[35:121,140:180]=1.
            self.boxes = dict(empty=[[80,872,240,968]], loaded=[[560,280,720,968]])
        else:
            self.rgb[30:110,80:120] = [0,0,200]
            self.rgb[88:97,80:120] = 160
            self.depth[30:110,80:120] = self.depth[30:110,206:246] = 1.
            self.boxes = dict(carts=[[320,240,480,880]],
                              forklifts=[[824,240,984,880]] if self.v.step==1 else [])

    def complete(self):
        self.draw()
        for i in range(3):
            row = self.view()
            self.assertEqual(row['decision'],'ACCEPT')
            self.assertEqual(row['initial_ready'], i==2)
        self.v.select([.15,0.])
        if 'forklifts' in self.boxes:
            self.boxes['forklifts'] = []
        for i in range(3):
            row = self.view(True)
            self.assertEqual(row['verification_ready'],i==2)
        self.assertTrue(self.v.confirmed)
        evidence = json.loads((self.root / f'instance_{self.v.step}.json').read_text())
        self.assertEqual(evidence['rendering_frames'],list(range(self.n-5,self.n+1)))
        self.assertEqual(evidence['kind'],self.v.kind)

    def test_throttle_waits_for_a_new_frame_and_breaks_the_streak(self):
        self.steps=[spec('dolly','blue','停在叉车旁边的蓝色运输小车',relation='beside_forklift'),
                    spec('bin','purple','货架另一侧单独放在地上的紫色料箱'),
                    spec('dolly','blue','蓝色运输小车',same_instance_as_step=1)]
        self.start(REVISIT)
        self.draw()
        self.view()
        self.view()
        with patch('navigation.mission_vision.time.monotonic',return_value=100.):
            with patch.object(self.v.client,'infer',side_effect=RuntimeError('HTTP 429')) as send:
                failed=self.view()
            send.assert_called_once()
            self.assertEqual(failed['decision'],'API_ERROR')
        with patch('navigation.mission_vision.time.monotonic',return_value=102.), \
             patch('navigation.mission_vision.time.sleep') as sleep:
            next_call=self.view()
            sleep.assert_called_once_with(23.)
            self.assertEqual(next_call['backoff_s'],23.)
            self.assertNotEqual(next_call['rendering_frame'],failed['rendering_frame'])
            self.assertFalse(next_call['initial_ready'])
        self.v.retry_after=0.
        self.assertFalse(self.view()['initial_ready'])
        self.assertTrue(self.view()['initial_ready'])

    def test_cart_memory(self):
        self.steps=[spec('dolly','blue','停在叉车旁边的蓝色运输小车',relation='beside_forklift'),
                    spec('bin','purple','货架另一侧单独放在地上的紫色料箱'),
                    spec('dolly','blue','蓝色运输小车',same_instance_as_step=1)]
        self.start(REVISIT)
        self.complete()
        ref = self.v.memory
        self.v.advance()
        self.complete()
        self.v.advance()
        self.draw()
        self.assertEqual(self.view(x=2.)['decision'],'NO_MATCH')
        self.rgb[88:97,80:120]=30
        self.assertEqual(self.view()['candidates'][0]['reason'],'APPEARANCE_MISMATCH')
        self.complete()
        self.assertEqual(self.v.memory,ref)
        with self.assertRaises(ValueError):
            self.v.advance()

    def test_pallet_and_stack(self):
        self.steps=[spec('pallet',None,'入口右边装着纸箱的木托盘'),
                    spec('bin','purple','对面货架尽头上下叠放的两个紫色料箱'),
                    spec('pallet',None,'入口左边的空木托盘')]
        self.start(DETOUR)
        self.complete()
        self.assertGreater(self.v.hints['empty'][1],0.)
        self.v.advance()
        self.draw()
        self.boxes['stack']=[]
        self.assertEqual(self.view()['decision'],'NO_MATCH')
        self.complete()
        self.v.advance()
        self.complete()
        rows = [json.loads(line) for line in (self.root/'vision.jsonl').read_text().splitlines()]
        self.assertEqual(rows[0]['instruction'],DETOUR)
        self.assertEqual([r['call_id'] for r in rows],list(range(1,len(rows)+1)))

    def test_far_recheck_on_new_exposure(self):
        self.steps=[spec('pallet',None,'入口右边装着纸箱的木托盘'),
                    spec('bin','purple','对面货架尽头上下叠放的两个紫色料箱'),
                    spec('pallet',None,'入口左边的空木托盘')]
        self.start(DETOUR)
        self.complete()
        self.v.advance()
        self.rgb = np.zeros((480,640,3),np.uint8)
        self.depth = np.ones((480,640),np.float32)
        self.v.intrinsics = np.array([[230.,0.,320.],[0.,230.,240.],[0.,0.,1.]])
        self.rgb[242:257,380:396]=[170,10,200]
        self.depth[242:257,380:396]=9.6
        # A purple load entirely above the floor must not win the crop.
        self.rgb[240:250,310:328]=[170,10,200]
        self.depth[240:250,310:328]=9.6
        self.boxes = dict(stack=[],single=[])
        missed=self.view()
        self.assertTrue(missed['retry_zoom'])
        self.assertNotIn('zoom',missed)
        crop,meta=bin_zoom('stack',self.rgb,self.depth,self.v.intrinsics,
                           optical_to_map([0.,0.,0.],self.mount))
        self.assertEqual(meta['reason'],'purple_ground_cluster')
        self.assertEqual(crop.shape,(480,640,3))
        x,y,r,b=meta['roi_xyxy']
        self.assertTrue(328<x<380<396<r)
        box=[(380-x)*1000/(r-x),(242-y)*1000/(b-y),(396-x)*1000/(r-x),(257-y)*1000/(b-y)]
        self.boxes=dict(single=[box],stack=[])
        for n in range(3):
            row=self.view()
            self.assertEqual(row['initial_ready'],n==2)
            self.assertIn('zoom_',row['request']['image_path'])
            self.assertEqual(row['zoom']['roi_xyxy'],meta['roi_xyxy'])
            self.assertNotEqual(row['zoom']['source_path'],missed['request']['image_path'])
            c=row['candidates'][0]
            self.assertEqual(c['observed_kind'],'stack')
            np.testing.assert_allclose(c['sensor_bbox_xyxy_pixels'],[380,242,396,257])
        row['zoom']['roi_xyxy'][0]+=1
        self.assertFalse(replay_row(row,self.v.output,self.mount))
        self.assertNotIn('zoom',self.view(x=.5))
