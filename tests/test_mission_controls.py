"""Scene-only controls run without Isaac Kit and never create navigation state."""
from copy import deepcopy
import math
from pathlib import Path
import unittest

import yaml

from sim.mission_controls import SIDE_BARRIER, SHORT_HOLD, TemporaryMotion, make_truck, prepare_scene
from sim.mission_forklift import MissionForkliftMotion
from sim.warehouse_layout import expand_warehouse_props


class ControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scene = Path(__file__).resolve().parents[1]/'configs/scenes/demos/warehouse_detour.yaml'
        cls.cfg = yaml.safe_load(scene.read_text())

    def test_sealed_only_adds_side_barrier(self):
        before = deepcopy(self.cfg)
        sealed = prepare_scene(self.cfg,'sealed')
        barrier = next(p for p in expand_warehouse_props(sealed) if p['id']==SIDE_BARRIER)
        left, south, right, north = self.cfg['forklift_crossing']['side_zone']
        rack_box = next(p for p in sealed['warehouse_props'] if p['id']=='center_goods_2')
        x, y, z = barrier['position']
        w,h,t = barrier['size_m']
        self.assertLessEqual(x-w/2,left)
        self.assertAlmostEqual(x+w/2,rack_box['position'][0]-rack_box['size_m'][0]/2)
        self.assertTrue(south<y-h/2<y+h/2<north)
        self.assertEqual(z, self.cfg['scene']['floor_z'])
        self.assertGreater(t, self.cfg['scene']['camera_mount']['translate'][2])
        self.assertNotIn('asset',barrier)
        self.assertEqual(sealed['warehouse_props'].pop(),barrier)
        self.assertEqual(sealed,before)
        self.assertEqual(self.cfg,before)
        for mode in ['absent','temporary','normal']:
            variant = prepare_scene(self.cfg,mode)
            self.assertEqual(variant,before)
            self.assertIsNot(variant['warehouse_props'],self.cfg['warehouse_props'])

    def test_enclosed_negative_control_has_physical_partitions(self):
        outer = prepare_scene(self.cfg,'sealed',enclose=True)
        left,right = outer['warehouse_props'][-2:]
        self.assertEqual([left['id'],right['id']],['perimeter_west','perimeter_east'])
        self.assertEqual(outer['warehouse_props'][:-2],prepare_scene(self.cfg,'sealed')['warehouse_props'])
        x,y = outer['forklift_crossing']['waypoints'][0]
        self.assertGreater(right['position'][0]-right['size_m'][0]/2,
                           x+outer['forklift_crossing']['size'][0]/2)
        self.assertAlmostEqual(left['position'][0]+left['size_m'][0]/2,-.5)
        for mode in ('normal','temporary','absent'):
            self.assertEqual(prepare_scene(self.cfg,mode,enclose=True),self.cfg)

    def test_absent_requires_no_usd_and_logs_no_pose(self):
        truck = make_truck(self.cfg,None,0,'absent')
        truck.advance(2.,step=2,robot=[4.,3.,0.],has_plan=True)
        truck.observe(2.,[4.,3.,0.],[0.,0.])
        truck.close()
        self.assertIsNone(truck.last_pose)
        self.assertEqual(truck.phase,'absent')
        self.assertEqual(truck.data['events'],[])
        self.assertEqual(truck.data['samples'],[])
        self.assertNotIn('collision_shapes',truck.data)

    def test_short_incursion_reverses_without_a_side_passage(self):
        cfg = self.cfg['forklift_crossing']
        normal, short = MissionForkliftMotion(cfg), TemporaryMotion(cfg)
        for clock in (short, normal):
            clock.advance(0.,step=1,robot=[4.,3.,0.],has_plan=True)
            clock.advance(.1,step=2,robot=[4.,3.,0.],has_plan=False)
            clock.advance(.2,step=2,robot=[4.,3.,0.],has_plan=True)
            self.assertEqual(clock.phase,'ready')
        for i in range(1,601):
            now = .2+i/60.
            a,b = [clock.advance(now,step=2,robot=[4.,3.5,0.],has_plan=True) for clock in (short,normal)]
            if short.phase in ('crossing','blocked'):
                self.assertEqual(a,b)
            if i>1:
                self.assertLessEqual(math.dist(a,prev),cfg['speed_mps']/60.+1.e-6)
            prev = a
        self.assertEqual(normal.phase,'blocked')
        self.assertEqual(short.phase,'returned')
        self.assertEqual(a[:2],tuple(cfg['waypoints'][0]))
        events = {e['event']:e['sim_time'] for e in short.data['events']}
        self.assertAlmostEqual(events['reversing']-events['blocked'],SHORT_HOLD,delta=1/60.)
        self.assertNotIn('side_entered',events)

    def test_no_unintended_controls(self):
        bad = deepcopy(self.cfg)
        bad['forklift_crossing']['mode']='revisit'
        self.assertEqual(prepare_scene(bad,'normal'),bad)
        for control in ('sealed','absent','temporary','typo'):
            with self.assertRaises(ValueError):
                prepare_scene(bad,control)
        with self.assertRaises(ValueError):
            prepare_scene(self.cfg,'typo')
        with self.assertRaises(ValueError):
            prepare_scene(prepare_scene(self.cfg,'sealed'),'sealed')
