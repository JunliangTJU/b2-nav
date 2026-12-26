"""In-memory 60 Hz fixtures. No simulator, maps, real logs or network required."""
import json
import math
from types import SimpleNamespace
import unittest

from scripts.demo.encounter_report import Trace
from sim.mission_forklift import ShuttleMotion
from tests.test_shuttle import scene, score


def fixture(release=15., x=4.7):
    cfg = scene()
    truck = ShuttleMotion(cfg["forklift_crossing"], shuttle="moving")
    truck.data["contact_reports"] = 0
    result = dict(scene="revisit",task="u5",tag="test",ok=True,dt=1/60.,contact_reports=0,
                  args=dict(shuttle=True,close_stop=True,moving_pass=True),forklift=truck.data)
    d = SimpleNamespace(cfg=cfg,result=result,evaluation=[],ticks=[],events=[],
                        vision=[dict(step=3,stage="initial",sim_time=62.)])
    brake = 1.5
    position = (x,5.0,math.pi/2)
    for i in range(1,3841):
        t = i/60.
        step = 1 if i<30 else 2 if t<61 else 3
        pose = truck.advance(t,step=step,robot=position,has_plan=step==2)
        braking = brake<=t<release
        distance = .30*max(0,min(t-.5,brake-.5)) + .30*max(0,min(t-release,7.))
        position = (x,5.5+distance if i>=30 else 5.,math.pi/2)
        v = .30 if .5<t<=brake or release<t<=release+7. else 0.
        cmd = .30 if .5<=t<brake or release<=t<release+7. else 0.
        d.ticks.append(dict(step=step,sim_time=t,phase="search",camera_frame=i,scan_time=t-.01,
            mode="stop" if braking else "ppo",command=[cmd,0.],measured=[v,0.],
            interlock="brake" if braking else None,path_id=1))
        d.evaluation.append(dict(sim_time=t,position=position,truck=pose,
                                 truck_phase=truck.phase,contact_reports=0))
        if t==brake:
            d.events.append(dict(event="brake",step=2,sim_time=t,hit_count=12,scan_time=t-.01,camera_frame=i))
        if t==release:
            proof=dict(points=4,scan_hits=0,depth_hits=0,hit_points=0,scan_clear=4,depth_clear=4,
                       clear_points=4,clear_fraction=1.,clear=True)
            d.events.append(dict(event="resume",step=2,sim_time=t,scan_time=t-.01,camera_frame=i,
                                 probes=[[0.,0.]]*4,proof=proof))
    return d


class MovingPassTests(unittest.TestCase):
    def test_complete_traversal_during_slow_approach(self):
        d = fixture()
        checks,metrics = score(d)
        self.assertTrue(all(checks.values()),checks)
        m = metrics["moving_pass"]
        self.assertTrue(m["passed"])
        self.assertEqual(Trace.from_records(d).report()["moving_pass"],m)
        self.assertLess(m["stationary_s"],m["resume_s"])
        self.assertLess(m["resume_s"],m["resumed_motion_s"])
        self.assertLess(m["resumed_motion_s"],m["entry_s"])
        self.assertLess(m["entry_s"],m["axis_crossing_s"])
        self.assertLess(m["axis_crossing_s"],m["exit_s"])
        self.assertLess(m["exit_s"],m["truck_parked_s"])
        self.assertAlmostEqual(m["robot_mean_speed_mps"],.30)
        self.assertAlmostEqual(m["truck_min_speed_mps"],.11)
        self.assertAlmostEqual(m["truck_max_speed_mps"],.11)
        self.assertAlmostEqual(m["truck_displacement_m"],m["duration_s"]*.11)
        self.assertAlmostEqual(m["robot_displacement_m"],.88)
        self.assertGreater(m["min_gap_m"],0)
        self.assertAlmostEqual(metrics["shuttle_elapsed_s"],2.305/.11+11.525/.36+.8,delta=1/60.)
        json.dumps(metrics,allow_nan=False)

    def test_one_frozen_or_reversed_tick_even_at_boundary_fails(self):
        for field in ("entry_s","axis_crossing_s","exit_s"):
            for ticks_back in (1,2):
                d=fixture()
                trace=Trace.from_records(d)
                idx=trace.index[trace.moving_pass()[field]]
                d.evaluation[idx]["truck"]=d.evaluation[idx-ticks_back]["truck"]
                checks,_=score(d)
                self.assertFalse(checks["moving_continuous_truck"])
                self.assertFalse(checks["moving_pass"])
                self.assertFalse(checks["shuttle_speed"])

    def test_stale_or_unsupported_release_and_nonzero_command_fail(self):
        d=fixture()
        d.events[-1]["scan_time"]=1.4
        self.assertFalse(score(d)[0]["moving_fresh_release"])
        d=fixture()
        d.events[-1]["proof"]["scan_hits"]=1
        self.assertFalse(score(d)[0]["moving_fresh_release"])
        d=fixture()
        d.ticks[400]["command"][1]=.01
        self.assertFalse(score(d)[0]["moving_zero_hold"])
        d=fixture()
        for tick in d.ticks:
            tick["measured"]=[.30,0.]
        self.assertFalse(score(d)[0]["moving_stationary"])
        d=fixture()
        for tick in d.ticks[900:]:
            tick["measured"]=[0.,0.]
        self.assertFalse(score(d)[0]["moving_resumed_motion"])

    def test_incomplete_crossing_or_late_release_fails(self):
        d=fixture()
        for row in d.evaluation[1080:]:
            row["position"]=d.evaluation[1079]["position"]
        self.assertFalse(score(d)[0]["moving_occupied_strip"])
        d=fixture(release=54.)
        checks,_=score(d)
        self.assertFalse(checks["moving_before_parking"])
        self.assertFalse(checks["moving_continuous_truck"])
        d=fixture(release=24.)
        checks,_=score(d)
        self.assertFalse(checks["moving_continuous_truck"])
        self.assertTrue(checks["shuttle_clock"])

    def test_unrelated_brake_or_next_step_cannot_supply_missing_proof(self):
        d=fixture()
        d.events.insert(1,dict(d.events[0],sim_time=3.,scan_time=2.99,camera_frame=180))
        self.assertFalse(score(d)[0]["moving_pass"])
        d=fixture()
        for tick in d.ticks[1000:]:
            tick["step"]=3
        self.assertFalse(score(d)[0]["moving_pass"])

    def test_close_encounter_and_false_speed_profile(self):
        d=fixture(x=3.35)
        self.assertFalse(score(d)[0]["moving_safe_gap"])
        d=fixture()
        d.result["forklift"]["speed_profile"]["approach_fraction"]=.45
        self.assertFalse(score(d)[0]["shuttle_profile"])
        d=fixture()
        d.evaluation[1000]["contact_reports"]=1
        self.assertFalse(score(d)[0]["moving_safe_gap"])


if __name__=="__main__":
    unittest.main()
