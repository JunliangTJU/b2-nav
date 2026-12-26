"""Offline presentation checks only. Never start a simulation or encode a video."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image, ImageChops

from scripts.demo.encounter_clip import PassageTrace, clip_bounds
from scripts.demo.incremental_gallery import IncrementalGallery
from scripts.demo.render_incremental import TruckTrace


class MovingPassPresentationTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.world, self.ticks = [], []
        x = 0.
        for i in range(1, 901):
            t = i/60
            x += (.36 if t<9 else .11)/60
            self.world.append(dict(sim_time=t,position=[0.,.3*t,0.],truck=[x,0.,0.],truck_phase='crossing'))
            self.ticks.append(dict(sim_time=t,step=2))
        self.write('ticks.jsonl', self.ticks)
        self.write('evaluation.jsonl', self.world)
        stamps = dict(entry_s=8.,axis_crossing_s=9.,exit_s=10.)
        self.result = dict(passed=True,brake_s=5.,checked_steps=121,duration_s=2.,min_gap_m=.54,
                           robot_path_m=.60,truck_path_m=.47,truck_min_speed_mps=.11,truck_max_speed_mps=.36,
                           robot_entry_speed_mps=.30,robot_axis_speed_mps=.30,robot_exit_speed_mps=.30,
                           checks=dict(continuous_truck=True),**stamps)
        e = dict(step=2,brake_s=5.,stationary=dict(sim_s=5.2),resumed_motion=dict(sim_s=7.2),
                 zero_commands_throughout=True,passage=dict(passed=True,**stamps))
        self.report = dict(tag=self.folder.name,moving_pass=self.result,truck_trigger_s=4.,encounters=[e])
        self.times = [i/12 for i in range(180)]
        self.info = dict(args=dict(close_stop=True,moving_pass=True),
                         forklift=dict(events=[],speed_profile=dict(cruise_mps=.36,approach_mps=.11,
                                                                  approach_fraction=.5)))
        (self.folder/'encounter.json').write_text(json.dumps(self.report))

    def write(self, path, data):
        (self.folder/path).write_text(''.join(json.dumps(r)+'\n' for r in data))

    def test_measurements_and_phase_boundaries(self):
        trace = PassageTrace(self.folder)
        self.assertTrue(trace.confirmed)
        self.assertIsNone(trace.phase(7.99))
        for t,key in ((8.,'entry_s'),(9.,'axis_crossing_s'),(10.,'exit_s')):
            self.assertEqual(trace.phase(t),key)
            robot,truck=trace.at(t)
            self.assertAlmostEqual(robot,.30)
            self.assertAlmostEqual(truck,.36 if t<9 else .11)
        self.assertIsNone(trace.phase(12.01))

    def test_unconfirmed_without_kinematic_evidence(self):
        self.result['passed']=False
        self.assertFalse(PassageTrace(self.folder,self.report).confirmed)
        self.result['passed']=True
        self.world[515]['truck']=self.world[514]['truck']
        self.assertFalse(PassageTrace(self.folder,self.report,self.world).confirmed)
        self.ticks[200]['sim_time']+=.1
        self.write('ticks.jsonl', self.ticks)
        with self.assertRaises(ValueError):
            PassageTrace(self.folder)

    def test_clip_uses_only_selected_encounter(self):
        self.report['encounters'].insert(0,dict(self.report['encounters'][0],brake_s=4.5))
        i,j,e=clip_bounds(self.report,self.times)
        self.assertEqual((self.times[i],self.times[j],e['brake_s']),(2.,12.,5.))
        self.result['exit_s']+=.5
        self.assertIsNone(clip_bounds(self.report,self.times))
        self.result['passed']=False
        self.assertIsNone(clip_bounds(self.report,self.times))

    def test_camera_centers_and_future_markers_are_untouched(self):
        ref = Image.new('RGB',(1920,1200),'white')
        trace = TruckTrace(self.folder,self.info)
        image = ref.copy()
        trace.panel(image,8.5)
        diff = ImageChops.difference(ref,image)
        self.assertIsNotNone(diff.getbbox())
        for box in [(84,162,596,482),(84,650,596,970),(1306,591,1562,783)]:
            self.assertIsNone(diff.crop(box).getbbox())
        # Change only the future axis and exit events. The current overlay must be identical.
        self.result.update(passed=False,axis_crossing_s=9.25,exit_s=10.5)
        (self.folder/'encounter.json').write_text(json.dumps(self.report))
        other = ref.copy()
        TruckTrace(self.folder,self.info).panel(other,8.5)
        self.assertIsNone(ImageChops.difference(image,other).getbbox())

    def test_gallery_shows_actual_speeds_and_no_false_pass(self):
        g=IncrementalGallery.__new__(IncrementalGallery)
        g.motion=PassageTrace(self.folder)
        g.stamps,g.fps=self.times,12
        result=g.passage_panel()
        for token in ('机器人 0.300 m/s','叉车 0.360 m/s','叉车 0.110 m/s','完成穿越'):
            self.assertIn(token,result)
        self.assertEqual(result.count('data-seek='),3)
        self.result.update(passed=False,axis_crossing_s=None,exit_s=None)
        g.motion=PassageTrace(self.folder,self.report)
        self.assertNotIn('完成穿越',g.passage_panel())
        self.assertEqual(g.passage_panel().count('data-seek='),1)


if __name__=='__main__':
    unittest.main()
