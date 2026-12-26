"""Relocated frozen observations. The old project path is intentionally unavailable."""
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from brain.agent import NavigationAgent
from navigation.mission_vision import bin_zoom, detect, measure
from perception.rgbd import optical_to_map
from scripts.demo.replay_mission_vision import replay_row, verified_request_image


class RelocatedVisionTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name).resolve()
        self.old = base/'original'
        self.new = base/'恢复 项目'
        self.suffix = Path('outputs/runs/navigation/u5_20261222_123456_789012_semantic')
        self.images = self.new/self.suffix
        self.images.mkdir(parents=True)
        self.mount = dict(translate=[0.,0.,.75])
        self.pose = [0.,0.,0.]
        self.tf = optical_to_map(self.pose,self.mount)
        self.k = np.array([[230.,0.,320.],[0.,230.,240.],[0.,0.,1.]])
        self.rgb = np.zeros((480,640,3),np.uint8)
        self.depth = np.ones((480,640),np.float32)
        self.rgb[242:257,380:396] = [170,10,200]
        self.depth[242:257,380:396] = 9.6
        self.raw = self.images/'rgb_31.png'
        self.archive = self.raw.with_suffix('.npz')
        cv2.imwrite(str(self.raw),self.rgb[:,:,::-1])
        np.savez(self.archive,intrinsics=self.k,depth=self.depth,map_from_optical=self.tf)

    def record(self, zoomed=False):
        row = dict(rendering_frame=31,pose=self.pose,kind='stack',stage='initial',
                   rgbd_sha256=sha256(self.archive.read_bytes()).hexdigest(),
                   decision='ACCEPT',verification_ready=False)
        image = self.raw
        x,y,r,b = 0,0,640,480
        if zoomed:
            crop,meta = bin_zoom('stack',self.rgb,self.depth,self.k,self.tf)
            x,y,r,b = meta['roi_xyxy']
            row['zoom'] = dict(meta,source_path=str(self.old/self.suffix/self.raw.name),
                               source_sha256=sha256(self.raw.read_bytes()).hexdigest())
            image = self.images/'zoom_31.png'
            cv2.imwrite(str(image),crop[:,:,::-1])
        row['image_sha256'] = sha256(image.read_bytes()).hexdigest()
        box = [(380-x)*1000/(r-x),(242-y)*1000/(b-y),(396-x)*1000/(r-x),(257-y)*1000/(b-y)]
        row['response'] = dict(backend='api',text=json.dumps(dict(stack=[box],single=[])))

        def infer(payload, stage):
            row['request'] = payload
            return row['response']

        boxes = detect(NavigationAgent(infer),'stack',self.old/self.suffix/image.name,
                       self.rgb.shape,'initial',row.get('zoom'))
        c = measure(boxes[0],self.rgb,self.depth,self.k,self.tf)
        row.update(candidates=[dict(c,reason='ACCEPT')],xy=c['position'][:2])
        return row

    def replay(self, row):
        return replay_row(row,self.images,self.mount,recorded_root=self.old)

    def test_explicit_remap_only_and_read_only_log(self):
        for zoomed in [False, True]:
            with self.subTest(zoom=zoomed):
                row = self.record(zoomed)
                original = deepcopy(row)
                self.assertFalse(self.old.exists())
                self.assertTrue(self.replay(row))
                self.assertFalse(replay_row(row,self.images,self.mount,recorded_root=self.new))
                with patch.dict(os.environ,VLN_RECORDED_PROJECT_ROOT=str(self.old)):
                    self.assertTrue(replay_row(row,self.images,self.mount))
                    local = verified_request_image(row,self.images)
                    self.assertEqual(local,self.images/('zoom_31.png' if zoomed else 'rgb_31.png'))
                self.assertEqual(row,original)

    def test_invalid_path_rejected_before_reading(self):
        row = self.record()
        path = row['request']['image_path']
        with patch.object(Path,'read_bytes',side_effect=AssertionError('unexpected read')):
            for invalid in [path.replace('u5_', 'u4_'),path.replace('789012','789013'),
                            path.replace('original','other'),path.replace('/rgb','/../rgb'),
                            path.replace('/rgb','//rgb'),path.replace('31.png','32.png'),
                            '../rgb_31.png','/tmp/rgb_31.png']:
                row['request']['image_path'] = invalid
                self.assertFalse(self.replay(row))
            row['request']['image_path'] = path
            for frame in ['31','../31',True,31.0,-1]:
                row['rendering_frame'] = frame
                self.assertFalse(self.replay(row))

    def test_zoom_binds_original_and_depth(self):
        row = self.record(True)
        for field in ('image_sha256','rgbd_sha256'):
            self.assertFalse(self.replay(dict(row,**{field:'0'*64})))
        for field,value in [('source_sha256','0'*64),('source_path',str(self.raw)),
                            ('roi_xyxy',[0,0,640,480])]:
            self.assertFalse(self.replay(dict(row,zoom=dict(row['zoom'],**{field:value}))))
        changed = deepcopy(row)
        changed['candidates'][0]['sensor_bbox_xyxy_pixels'][0] += 1
        self.assertFalse(self.replay(changed))
        changed = deepcopy(row)
        changed['request']['prompt'] += '!'
        self.assertFalse(self.replay(changed))
        zoom = self.images/'zoom_31.png'
        cv2.imwrite(str(zoom),np.zeros_like(self.rgb))
        row['image_sha256'] = sha256(zoom.read_bytes()).hexdigest()
        self.assertFalse(self.replay(row))

    def test_api_error_still_requires_this_frames_files(self):
        row = self.record()
        row.pop('response')
        row.update(decision='API_ERROR',xy=None,candidates=[])
        self.assertTrue(self.replay(row))
        self.assertEqual(verified_request_image(row,self.images,recorded_root=self.old),self.raw)
        moved = self.archive.rename(self.new/'other.npz')
        self.archive.symlink_to(moved)
        self.assertFalse(self.replay(row))
        with self.assertRaises(ValueError):
            verified_request_image(row,self.images,recorded_root=self.old)
