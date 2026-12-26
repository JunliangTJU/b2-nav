"""Synthetic RGB-D + stubbed local transport. Never opens the network or a map file."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from navigation.online_vision import INSTRUCTION, OnlineVision
from scripts.demo.audit_online_vision import audit_vision


STEP = dict(action='approach_and_stop', target_category='dolly', target_color='blue',
            target_description='停在叉车旁边的蓝色运输小车', relation='beside_forklift')
CART = [320, 240, 480, 880]
TRUCK = [824, 240, 984, 880]


class OnlineVisionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.k = np.array([[100., 0., 100.], [0., 100., 50.], [0., 0., 1.]])
        self.mount = dict(translate=[0., 0., .75])
        self.rgb = np.zeros((125, 250, 3), np.uint8)
        self.rgb[30:110, 80:120] = [0, 0, 200]
        self.rgb[88:97, 80:120] = 160
        self.depth = np.zeros((125, 250), np.float32)
        self.depth[30:110, 80:120] = self.depth[30:110, 206:246] = 1.
        self.det = dict(carts=[CART], forklifts=[TRUCK])
        self.step = STEP.copy()
        self.calls = []

        def infer(payload, timeout):
            self.calls.append(payload)
            if 'image_path' not in payload:
                self.assertIn(INSTRUCTION, payload['prompt'])
                return dict(model='unit-test', backend='api', text=json.dumps(dict(steps=[self.step])))
            self.assertEqual(set(payload), {'image_path', 'prompt', 'max_new_tokens'})
            np.testing.assert_array_equal(cv2.imread(payload['image_path'])[:, :, ::-1], self.rgb)
            if isinstance(self.det, Exception):
                raise self.det
            return dict(model='unit-test', backend='api', text=json.dumps(self.det))

        for p in (patch.dict(os.environ, VLN_U3_TAG='example', VLN_U3_TIMEOUT='60',
                             VLN_U3_ENDPOINT='http://127.0.0.1:8888', VLN_GATEWAY_TOKEN='test_only'),
                  patch('navigation.online_vision.RUNS', self.folder/'outputs/runs/navigation'),
                  patch('scripts.demo.audit_online_vision.ROOT', self.folder),
                  patch('navigation.online_vision.InferenceClient.infer', side_effect=infer),
                  patch('perception.approach.ApproachMap.load', side_effect=AssertionError)):
            p.start()
            self.addCleanup(p.stop)

    def start(self):
        self.vision = OnlineVision('example', self.folder, self.k, self.mount)
        self.addCleanup(self.vision.close)

    def observe(self, i, verify=False, x=0.):
        return self.vision.observe(i * .2, [x, 0., 0.], self.rgb, self.depth,
                                   verify, rendering_frame=i)

    def audit(self, missing=False):
        scene = dict(scene=dict(floor_z=0, camera_mount=self.mount),
                     validation=dict(revisit_target_id='target'),
                     warehouse_props=[dict(id=name, position=[x, 0., 0.], category='dolly',
                                           size_m=[.5, .5, 1.])
                                      for name, x in [('target', 2.), ('other', 1.)]],
                     forklift_crossing=dict(waypoints=[[2., -1.26]], size=[.5, .5, 1.]))
        config = self.folder/'configs/scenes/demos/warehouse_revisit.yaml'
        config.parent.mkdir(parents=True, exist_ok=True)
        config.write_text(json.dumps(scene))
        ticks, tf, evaluation = [], [], []
        for i in range(1, 13):
            pose = [0. if i == 1 else 1., 0., 0.]
            tf.append(json.dumps(dict(sim_time=i*.2, map_pose=pose)))
            ticks.append(dict(sim_time=i*.2, camera_frame=i, command=[0.,0.]))
            evaluation.append(dict(sim_time=i*.2, position=pose))
        (self.folder/'tf.jsonl').write_text('\n'.join(tf))
        result = dict(tag='example', args=dict(omit_target=missing),
                      phase='failed' if missing else 'finish', ok=not missing, reason='预算耗尽')
        return audit_vision(self.folder, result, ticks, evaluation)

    def test_must_retain_relation(self):
        del self.step['relation']
        with self.assertRaisesRegex(ValueError, '参照物'):
            self.start()

    def test_reject_then_acquire_and_verify(self):
        self.start()
        self.det['forklifts'] = []
        row = self.observe(1)
        self.assertIsNone(row['xy'])
        self.assertEqual(row['candidates'][0]['reason'], 'NO_FORKLIFT_EVIDENCE')
        self.det['forklifts'] = [TRUCK]
        self.assertFalse(self.observe(2, x=1.)['initial_ready'])
        self.assertFalse(self.observe(3, x=1.)['initial_ready'])
        with self.assertRaises(ValueError):
            self.vision.select([1.15, 0.])
        row = self.observe(4, x=1.)
        self.assertTrue(row['initial_ready'])
        np.testing.assert_allclose(row['xy'], [2., .005])
        self.assertAlmostEqual(row['candidates'][0]['forklift_distance_m'], 1.26)
        self.vision.select([1.15, 0.])
        self.det['forklifts'] = []
        for i in (10, 11, 12):
            self.assertEqual(self.observe(i, True, 1.)['verification_ready'], i == 12)
        evidence = json.loads((self.folder/'instance.json').read_text())
        self.assertEqual(evidence['rendering_frames'], [2, 3, 4, 10, 11, 12])
        log = (self.folder/'vision.jsonl').read_text()
        self.assertNotIn('test_only', log)
        rows = list(map(json.loads, log.splitlines()))
        self.assertEqual([row['request'] for row in rows], self.calls)
        self.assertEqual(rows[0]['steps'], [STEP])
        for row in rows[1:]:
            self.assertGreater(row['wall_s'], 0)
            path = Path(row['request']['image_path'])
            self.assertEqual(row['image_sha256'], hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(row['rgbd_sha256'], hashlib.sha256(path.with_suffix('.npz').read_bytes()).hexdigest())

        checks, stats = self.audit()
        self.assertTrue(all(checks.values()), checks)
        self.assertEqual(stats['api_calls'], len(self.calls))
        self.assertAlmostEqual(stats['exploration_m'], 1.)
        self.assertGreaterEqual(stats['verification_stop_s'], 1.)
        path.write_bytes(b'corrupted image')
        self.assertFalse(self.audit()[0]['vision_rgbd_replay'])

    def test_missing_target_report(self):
        self.start()
        self.det['forklifts'] = []
        self.observe(1)
        self.det['carts'] = []
        self.observe(2, x=1.)
        checks, stats = self.audit(missing=True)
        self.assertTrue(all(checks.values()), checks)
        self.assertIsNone(stats['first_seen_s'])
        self.det = dict(carts=[CART], forklifts=[TRUCK])
        self.observe(3, x=1.)
        self.assertFalse(self.audit(missing=True)[0]['absent_no_false_match'])

    def test_error_breaks_continuity_and_old_frames_never_sent(self):
        self.start()
        for i in (1, 2):
            self.observe(i)
        with self.assertRaisesRegex(ValueError, '新渲染帧'):
            self.observe(2)
        self.assertEqual(len(self.calls), 3)
        self.det = TimeoutError('测试超时')
        self.assertEqual(self.observe(3)['decision'], 'API_ERROR')
        self.det = dict(carts=[CART], forklifts=[TRUCK])
        for i in (4, 5, 6):
            self.assertEqual(self.observe(i)['initial_ready'], i == 6)
        self.vision.select([.15, 0.])
        self.det['forklifts'] = []
        for i in (7, 8, 9):
            row = self.observe(i, verify=True, x=1.)
            self.assertEqual(row['candidates'][0]['reason'], 'POSITION_MISMATCH')
            self.assertFalse(row['verification_ready'])
        self.assertFalse((self.folder/'instance.json').exists())
        self.vision.reset_selection()
        self.det['forklifts'] = [TRUCK]
        self.assertFalse(self.observe(10)['initial_ready'])

    def test_missing_depth_cannot_reuse_evidence(self):
        self.start()
        self.depth[:] = np.nan
        with self.assertRaisesRegex(ValueError, 'RGB-D'):
            self.observe(1)
        self.assertEqual(len(self.calls), 1)


if __name__ == '__main__':
    unittest.main()
