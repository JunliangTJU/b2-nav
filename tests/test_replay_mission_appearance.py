"""Use a synthetic RGB-D exposure and no network access."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from brain.agent import NavigationAgent
from perception.instances import _measure
from perception.rgbd import optical_to_map
from scripts.demo.replay_mission_vision import replay_row


class CartAppearanceReplay(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.mount = {'translate':[0.,0.,.75]}
        pose = [0.,0.,0.]
        tf = optical_to_map(pose,self.mount)
        k = np.array([[100.,0.,100.],[0.,100.,50.],[0.,0.,1.]])
        depth = np.ones((125,250),np.float32)
        rgb = np.zeros((125,250,3),np.uint8)
        rgb[30:110,80:120] = (0,0,200)
        rgb[88:97,80:120] = 160
        image = self.folder/'rgb_10.png'
        self.crop = self.folder/'instance_10.png'
        cv2.imwrite(str(image),rgb[:,:,::-1])
        cv2.imwrite(str(self.crop),rgb[30:110,80:120,::-1])
        archive = image.with_suffix('.npz')
        np.savez(archive,depth=depth,intrinsics=k,map_from_optical=tf)
        response = dict(backend='api',text=json.dumps(dict(carts=[[320,240,480,880]],forklifts=[])))
        self.row = dict(rendering_frame=10,pose=pose,kind='revisit',stage='initial',
                        image_sha256=sha256(image.read_bytes()).hexdigest(),
                        rgbd_sha256=sha256(archive.read_bytes()).hexdigest(),
                        response=response,decision='ACCEPT',forklifts=[])

        def infer(payload, stage):
            self.row['request'] = payload
            return response

        boxes = NavigationAgent(infer).ground_instances(image,250,125,phase='initial',include_forklifts=False)
        self.c = _measure(boxes['carts'][0],depth,k,tf,12.)
        self.c.update(appearance=dict(body_samples=2200,trim_samples=240,blue_hue=120.,trim_contrast=.8),
                      reason='ACCEPT',crop=self.crop.name,crop_sha256=sha256(self.crop.read_bytes()).hexdigest())
        self.row.update(candidates=[self.c],xy=self.c['position'][:2])
        self.assertTrue(self.replay())

    def replay(self):
        return replay_row(self.row,self.folder,self.mount)

    def test_edited_appearance(self):
        for field in self.c['appearance']:
            with self.subTest(field=field):
                value = self.c['appearance'][field]
                self.c['appearance'][field] = value + 1
                self.assertFalse(self.replay())
                self.c['appearance'][field] = value

    def test_replaced_crop_and_updated_hash(self):
        bgr = cv2.imread(str(self.crop))
        bgr[0,0] = 255
        cv2.imwrite(str(self.crop),bgr)
        self.c['crop_sha256'] = sha256(self.crop.read_bytes()).hexdigest()
        self.assertFalse(self.replay())

    def test_rejected_candidate_still_checked(self):
        self.c.update(reason='POSITION_MISMATCH')
        del self.c['crop'],self.c['crop_sha256']
        self.row.update(decision='NO_MATCH',xy=None)
        self.assertTrue(self.replay())
        self.c['appearance']['trim_contrast'] = .1
        self.assertFalse(self.replay())
