"""Exercise the live task lifecycle with a synthetic RGB-D camera and a blank cost map."""
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from brain.mission import Mission
from perception.navigation_task import SemanticNavigationTask
from perception.rgbd import optical_to_map


CART = dict(action='approach_and_stop', target_category='dolly', target_color='blue',
            target_description='蓝色运输小车')
FIRST = dict(CART, relation='beside_forklift')
RETURN = dict(CART, same_instance_as_step=1)
BIN = dict(action='approach_and_stop', target_category='bin', target_color='purple',
           target_description='紫色料箱')


class InstanceMissionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.map = self.root/'map.yaml'
        self.map.write_text('image: map.pgm\nresolution: 0.05\norigin: [-2, -3, 0]\n')
        cv2.imwrite(str(self.root/'map.pgm'), np.full((140, 140), 255, np.uint8))
        self.rgb = np.zeros((128, 250, 3), np.uint8)
        self.depth = np.zeros((128, 250), np.float32)
        self.depth[30:110, 80:120] = self.depth[30:110, 206:246] = 1.
        self.rgb[30:110, 80:120] = [0, 0, 200]
        self.rgb[88:97, 80:120] = 160
        self.k = np.array([[100., 0., 100.], [0., 100., 50.], [0., 0., 1.]])
        self.pose = [0., 0., 0.]
        self.transform = optical_to_map(self.pose, {'translate': [0., 0., .75]})
        self.box = {'bbox_xyxy_pixels': [80., 30., 120., 110.]}
        self.truck = {'bbox_xyxy_pixels': [206., 30., 246., 110.]}
        self.mission = Mission([FIRST, RETURN], {})
        self.nav = dict(state='SUCCEEDED', task_id='nav')
        self.stop = {'passed': True}

    def begin(self):
        config = {'approach': {'robot_radius_m': .22}}
        task = SemanticNavigationTask('pending', config, self.map,
                                      self.root/str(self.mission.data['completed_steps']))
        self.mission.begin(task)
        return task

    def observe(self, task, idx, phase, *, blank=False):
        boxes = dict(carts=[] if blank else [self.box],
                     forklifts=[self.truck] if phase == 'initial' and task.data['step_index'] == 1 else [])
        task.observe(self.rgb, self.depth, self.k, self.transform, self.pose, idx, idx/10.,
                     phase, instance_boxes=boxes)

    def complete(self, task, start=1):
        for i in range(start, start+3):
            self.observe(task, i, 'initial')
        self.assertIsNotNone(task.select())
        task.data['navigation_task_id'] = 'nav'
        task.begin_verification()
        for i in range(start+3, start+6):
            self.observe(task, i, 'verification')
        self.assertTrue(task.finish('SUCCEEDED', self.stop))

    def commit_first(self):
        task = self.begin()
        self.complete(task)
        self.assertEqual(self.mission.data['instance_memory'], {})
        self.assertTrue(self.mission.finish(task, self.nav, self.stop, []))
        return task

    def test_three_steps_with_independent_midpoint_and_fresh_return(self):
        self.mission = Mission([FIRST, BIN, RETURN], {'instance_memory': {'1': {'untrusted': True}}})
        self.commit_first()
        memory = self.mission.data['instance_memory']['1']
        self.assertEqual(memory['rendering_frames'], list(range(1, 7)))
        self.assertEqual(len(memory['views']), 2)
        middle = self.begin()
        self.assertNotIn('instance_reference', middle.data)
        middle.data.update(state='SUCCEEDED', navigation_task_id='nav',
                           verification_checks=[dict(ok=True, rendering_frame=i) for i in range(7, 10)])
        self.assertTrue(self.mission.finish(middle, self.nav, self.stop, []))
        task = self.begin()
        self.assertIsNot(memory, task.data['instance_reference'])
        self.assertEqual(memory, task.data['instance_reference'])
        with self.assertRaises(ValueError):
            self.observe(task, 9, 'initial')
        self.complete(task, 10)
        self.assertTrue(self.mission.finish(task, self.nav, self.stop, []))
        self.assertEqual(self.mission.data['state'], 'SUCCEEDED')
        self.assertEqual(self.mission.data['steps'][2]['reidentified']['source_step'], 1)
        self.assertEqual(list(self.mission.data['instance_memory']), ['1'])

    def test_no_memory_if_parking_failed(self):
        task = self.begin()
        self.complete(task)
        self.assertFalse(self.mission.finish(task, self.nav, {'passed': False}, []))
        self.assertFalse(self.mission.data['instance_memory'])
        with self.assertRaises(RuntimeError):
            self.begin()

    def test_no_memory_if_crop_damaged_or_feedback_unrelated(self):
        for bad in ('crop', 'feedback', 'relation', 'association'):
            with self.subTest(bad=bad):
                self.mission = Mission([FIRST, RETURN], {})
                task = self.begin()
                self.complete(task)
                if bad == 'crop':
                    (task.output/'instance_6.png').write_bytes(b'bad')
                elif bad == 'feedback':
                    task.data['verification_checks'][0]['rendering_frame'] = 90
                elif bad == 'relation':
                    del task.data['selected']['forklift_distance_m']
                else:
                    task.data['verification'][1]['matches'][0].pop('selected_match')
                self.assertFalse(self.mission.finish(task, self.nav, self.stop, []))
                self.assertEqual(self.mission.data['reason'], 'INSTANCE_EVIDENCE_MISMATCH')
                self.assertFalse(self.mission.data['instance_memory'])

    def test_revisit_cannot_use_old_frames_or_detect_without_observation(self):
        self.commit_first()
        task = self.begin()
        with self.assertRaises(ValueError):
            self.observe(task, 6, 'initial')
        with self.assertRaises(ValueError):
            task.observe(self.rgb, self.depth, self.k, self.transform, self.pose, 7, .7,
                         'initial', detections_override=[])
        for i in range(8, 11):
            self.observe(task, i, 'initial', blank=True)
        self.assertIsNone(task.select())
        self.assertFalse(self.mission.finish(task, self.nav, self.stop, []))
        self.assertEqual(self.mission.data['completed_steps'], 1)

    def test_reversed_trim_values_and_unmeasurable_second_candidate(self):
        self.rgb[88:97, 80:120] = 45
        self.commit_first()
        task = self.begin()
        self.rgb[88:97, 80:120] = 160
        self.observe(task, 7, 'initial')
        self.assertEqual(task.data['instance_observations'][-1]['candidates'][0]['reason'],
                         'APPEARANCE_MISMATCH')
        self.rgb[88:97, 80:120] = 45
        task.observe(self.rgb, self.depth, self.k, self.transform, self.pose, 8, .8, 'initial',
                     instance_boxes=dict(carts=[self.box, {'bbox_xyxy_pixels': [140, 20, 190, 110]}],
                                         forklifts=[]))
        self.assertEqual(task.data['instance_observations'][-1]['decision'], 'AMBIGUOUS')
        self.assertFalse(task.data['initial'][-1]['matches'])
        self.complete(task, 9)
        self.assertTrue(self.mission.finish(task, self.nav, self.stop, []))

    def test_lost_or_replaced_reference_is_not_an_arrival(self):
        self.commit_first()
        task = self.begin()
        self.complete(task, 7)
        task.data['instance_reference']['position'][0] += .1
        self.assertFalse(self.mission.finish(task, self.nav, self.stop, []))
        self.assertNotIn('reidentified', self.mission.data['steps'][1])

    def test_memory_is_session_local_and_linked_to_confirmed_source(self):
        self.commit_first()
        self.mission.data['instance_memory']['1']['source_task_id'] = 'other task'
        with self.assertRaises(RuntimeError):
            self.begin()
        fresh = Mission([FIRST, RETURN], dict(self.mission.data))
        self.assertEqual(fresh.data['instance_memory'], {})

    def test_invalid_reference_graph(self):
        for plan in ([RETURN], [FIRST, dict(RETURN, same_instance_as_step=True)],
                     [BIN, RETURN], [FIRST, RETURN, dict(RETURN, same_instance_as_step=2)]):
            with self.assertRaises(ValueError):
                Mission(plan, {})
