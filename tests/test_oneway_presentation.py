"""Single-leg captions and selection of an audited clip, without video I/O."""
from pathlib import Path
import unittest

from scripts.demo.encounter_clip import ENCOUNTER_TAG, clip_bounds, oneway_report
from scripts.demo.incremental_gallery import IncrementalGallery, TAG
from scripts.demo.render_incremental import oneway_labels


class OneWayPresentationTests(unittest.TestCase):
    def setUp(self):
        self.tag = 'inc_oneway_20261223_100000_123456'
        self.passage = dict(passed=True,entry_s=12.,axis_crossing_s=14.,exit_s=17.)
        self.audit = dict(self.passage,brake_s=4.,truck_distance_m=4.61,
                          truck_min_speed_mps=.58,truck_max_speed_mps=.58,parked_hold_s=10.05)
        self.encounter = dict(step=2,brake_s=4.,stationary=True,resumed_motion=True,
                              zero_commands_throughout=True,passage=self.passage)
        self.report = dict(tag=self.tag,truck_trigger_s=2.,truck_speed_mps=.58,
                           truck_measured_wait_s=0.,oneway=self.audit,encounters=[self.encounter])

    def test_labels_and_compatibility(self):
        for name in (self.tag,self.tag.replace('oneway','shuttle')):
            self.assertTrue(TAG.fullmatch(name))
            self.assertTrue(ENCOUNTER_TAG.fullmatch(name))
        self.assertFalse(ENCOUNTER_TAG.fullmatch(self.tag.replace('oneway','revisit')))
        self.assertIsNone(oneway_report(Path(self.tag.replace('oneway','shuttle')),{}))
        with self.assertRaises(ValueError):
            oneway_report(Path(self.tag),dict(tag=self.tag,args=dict(close_stop=True,incremental=True,shuttle=True)))

    def test_no_future_event_and_no_configured_speed_as_measurement(self):
        top,measured,setting,timer=oneway_labels('ready',0.,0.,20.,.58)
        self.assertIn('待命',top)
        self.assertIn('0.00 m/s',measured)
        self.assertIn('0.58 m/s',setting)
        self.assertIn('不折返',setting)
        self.assertEqual(timer,'尚未出发')
        self.assertIn('0.58 m/s',oneway_labels('crossing',.58,1.,2.,.58)[1])
        self.assertIn('2.25 s',oneway_labels('parked',0.,4.61,2.25,.58)[3])

    def test_only_cut_the_matched_passage(self):
        times = [i/12 for i in range(252)]
        self.report['encounters'].insert(0,dict(self.encounter,brake_s=3.))
        i,j,selected = clip_bounds(self.report,times)
        self.assertIs(selected,self.encounter)
        self.assertEqual((times[i],times[j]),(0.,19.))
        self.audit['exit_s'] += 1.
        self.assertIsNone(clip_bounds(self.report,times))
        self.audit.update(self.passage,passed=False)
        self.assertIsNone(clip_bounds(self.report,times))
        del self.report['oneway']
        self.assertIsNone(clip_bounds(self.report,times))

    def test_single_trip_statistics_and_incomplete_run(self):
        g = IncrementalGallery.__new__(IncrementalGallery)
        g.oneway = self.report
        g.reports = dict(check=dict(checks=dict(oneway=True),metrics=dict(oneway=self.audit)))
        g.stamps,g.fps = [i/12 for i in range(252)],12
        events = [dict(event='crossing',sim_time=2.),dict(event='parked',sim_time=9.95)]
        g.info = dict(forklift=dict(events=events))
        note,cards = g.oneway_summary()
        labels = note+''.join(cards)
        for key in ('A→B','不折返','0.58 m/s','0.580 m/s','7.95 s','10.05 s','4.61 m','核对通过'):
            self.assertIn(key,labels)
        self.assertNotIn('驻留',labels)
        self.assertEqual(labels.count('data-seek='),2)
        events.pop()
        g.oneway = dict(oneway=dict(passed=False),truck_speed_mps=.58)
        note,cards = g.oneway_summary()
        self.assertNotIn('核对通过',note)
        self.assertNotIn('0.00 s',''.join(cards))
        self.assertEqual(''.join(cards).count('data-seek='),1)


if __name__ == '__main__':
    unittest.main()
