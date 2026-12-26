"""Use simulation frame stamps rather than the wall time of a VLM call."""
import unittest

from scripts.demo.encounter_clip import clip_bounds


class EncounterClipTests(unittest.TestCase):
    def setUp(self):
        self.times=[i/12 for i in range(1,720)]
        self.event=dict(brake_s=11.,zero_commands_throughout=True,step=2,
            stationary=dict(sim_s=11.1),resumed_motion=dict(sim_s=33.),
            passage=dict(passed=True,exit_s=40.5))
        self.report=dict(truck_trigger_s=10.,encounters=[self.event])

    def test_include_before_brake_and_after_exit(self):
        i,j,e=clip_bounds(self.report,self.times)
        self.assertIs(e,self.event)
        self.assertEqual(self.times[i],7.)
        self.assertEqual(self.times[j],42.5)

    def test_require_actual_stationary_and_passage(self):
        for change in [dict(step=3),dict(brake_s=8.),dict(stationary=None),
                       dict(resumed_motion=None),dict(zero_commands_throughout=False),
                       dict(passage={'entered':True,'passed':False})]:
            with self.subTest(change):
                report=dict(self.report,encounters=[dict(self.event,**change)])
                self.assertIsNone(clip_bounds(report,self.times))

    def test_boundary_at_end_of_short_video(self):
        times=self.times[:492]
        _,j,_=clip_bounds(self.report,times)
        self.assertEqual(j,len(times))


class HazardUpdateTests(unittest.TestCase):
    def test_use_new_observation_only_once_while_stopped(self):
        from scripts.demo.encounter_report import hazard_updates
        mark=dict(sim_time=1.,step=2,scan_time=.99,hazard=[1.,0.],event='clear_candidate')
        tick=dict(sim_time=1.,step=2,scan_time=.99,camera_frame=1,hazard=[1.,0.],
                  interlock='brake',command=[0.,0.])
        update=dict(tick,sim_time=1.2,scan_time=1.19,hazard=[1.,.1])
        after=dict(update,sim_time=1.3,scan_time=1.29,hazard=[1.,.2])
        events=hazard_updates([mark],[tick,update,after])
        self.assertEqual([r['sim_time'] for r in events],[1.2])
        self.assertEqual(events[0]['source'],'ticks.jsonl')
        for patch in (dict(interlock=None),dict(command=[.1,0.]),dict(scan_time=.99)):
            self.assertEqual(hazard_updates([mark],[tick,dict(update,**patch)]),[])
        explicit=dict(update,event='recross')
        self.assertEqual(hazard_updates([mark,explicit],[tick,update,after]),[])


class DecisionTests(unittest.TestCase):
    def test_sensor_only_brake_is_not_a_policy_vote(self):
        from scripts.demo.yield_slowmo import decision
        ticks=[dict(mode='ppo',step=2,control_id=k,sim_time=.05*k) for k in range(4)]
        controls=[dict(yield_probability=p,yield_active=i>0,
                       requested_command=[0.,0.] if i else [.3,0.])
                  for i,p in enumerate((.1,.84,.92,.4))]
        self.assertIs(decision(ticks,controls,.2),controls[1])
        controls[3]['yield_active']=False
        self.assertIsNone(decision(ticks,controls,.2))
        controls[3]['yield_active']=True
        controls[1]['yield_probability']=.31
        self.assertIsNone(decision(ticks,controls,.2))
