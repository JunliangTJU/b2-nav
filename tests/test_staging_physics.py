"""Synthetic logs for full-sweep staging checks. No simulator or experiment writes."""
import math
import unittest

from scripts.demo.check_staging import _audit
from scripts.demo.encounter_report import Trace
from tests.test_oneway_encounter import recording


def stage(arrival=15.):
    d=recording()
    # Robot advances from the south, turns to observe, then drives off again.
    for world,tick in zip(d.evaluation,d.ticks):
        t=world["sim_time"]
        if t<9.2:
            continue
        elapsed=min(t,arrival)-9.2+max(0.,min(t-arrival-2.,2.))
        world["position"]=[4.70,5.80+.30*elapsed,math.pi/2]
        v=.30 if 9.2<t<=arrival or arrival+2.<t<=arrival+4. else 0.
        tick.update(measured=[v,0.],command=[v,0.])
        if arrival<=t<arrival+2.:
            tick.update(phase="turn" if t<arrival+.3 else "observe",mode="stop",command=[0.,0.])
        elif t>=arrival+2.:
            tick.update(phase="approach")
    for t,key,phase in ((arrival,"arrival","search"),(arrival+.3,"stationary","observe"),
                        (arrival+1.5,"vision","observe")):
        d.events.append(dict(sim_time=round(60*t)/60,event=key,step=2,phase=phase,path_id=1))
    for event in d.events:
        event.setdefault("phase","search")
    return d


def analyze(d,controls=()):
    return _audit(Trace.from_records(d),sorted(d.events,key=lambda r:r["sim_time"]),controls)


class StagingPhysicsTests(unittest.TestCase):
    def test_outside_and_transit(self):
        report=analyze(stage())
        self.assertTrue(report["ok"],report)
        m=report["metrics"]
        self.assertEqual(len(m["search_arrivals"]),1)
        self.assertAlmostEqual(m["swept_box"]["length_m"],4.61+1.957)
        self.assertAlmostEqual(m["min_staging_gap_m"],7.54-6.75-.44)
        self.assertGreater(m["min_brake_gap_m"],0)
        self.assertEqual(m["stops_in_swept_region"],[])

    def test_body_intrusion_even_after_truck_has_parked_elsewhere(self):
        report=analyze(stage(13.6))
        m=report["metrics"]
        self.assertFalse(report["ok"])
        self.assertAlmostEqual(m["search_arrivals"][0]["arrival_gap_m"],-.07)
        self.assertGreater(m["search_arrivals"][0]["min_actual_truck_gap_m"],1.)
        self.assertAlmostEqual(m["non_emergency_stop_s"],2.)
        self.assertFalse(report["checks"]["observations_clear"])
        self.assertFalse(report["checks"]["no_non_emergency_stop"])

    def test_turn_or_drift_after_a_clear_arrival(self):
        d=stage(13.9)
        for row in d.evaluation:
            t=row["sim_time"]
            if 14.1<=t<16.:
                row["position"][1]-=min(.03,.05*(t-14.1))
        report=analyze(d)
        self.assertTrue(report["checks"]["arrivals_clear"])
        self.assertFalse(report["checks"]["staging_until_departure_clear"])
        self.assertLess(report["metrics"]["min_staging_gap_m"],0.)

    def test_observation_near_end_includes_fork_overhang(self):
        d=stage(13.)
        for row in d.evaluation:
            if 12.5<=row["sim_time"]<=15.:
                row["position"][0]=1.81-.95
        m=analyze(d)["metrics"]
        self.assertAlmostEqual(m["min_staging_gap_m"],-.1285)
        self.assertLess(m["observations"][0]["min_gap_m"],0.)

    def test_proven_traffic_stop_is_distinct_from_an_unexplained_dwell(self):
        d=stage()
        for row,tick in zip(d.evaluation,d.ticks):
            t=row["sim_time"]
            if 12.<=t<12.5:
                row["position"][1]=6.64
                tick.update(measured=[0.,0.],command=[0.,0.],mode="stop",interlock="brake")
        self.assertFalse(analyze(d)["checks"]["no_non_emergency_stop"])
        d.events.extend([dict(event="brake",sim_time=12.,step=2,phase="search",hit_count=12,scan_time=11.99),
                         dict(event="resume",sim_time=12.5,step=2,phase="search")])
        result=analyze(d)
        self.assertTrue(result["checks"]["no_non_emergency_stop"])
        self.assertEqual(result["metrics"]["stops_in_swept_region"][0]["kind"],"traffic_brake")
        self.assertTrue(result["checks"]["brake_evidence"])

    def test_ppoyield_is_not_inferred_from_zero_velocity(self):
        d=stage()
        for row,tick in zip(d.evaluation,d.ticks):
            if 12.<=row["sim_time"]<12.5:
                row["position"][1]=6.64
                tick.update(measured=[0.,0.],command=[0.,0.],mode="ppo",control_id=77)
        self.assertFalse(analyze(d)["checks"]["no_non_emergency_stop"])
        report=analyze(d,[dict(control_id=77,yield_active=True)])
        self.assertEqual(report["metrics"]["stops_in_swept_region"][0]["kind"],"ppo_yield")

    def test_no_arrival_incomplete_course_and_clock_errors(self):
        d=stage()
        d.events=[e for e in d.events if e["event"]!="arrival"]
        self.assertFalse(analyze(d)["checks"]["staging_evidence"])
        d=stage()
        d.evaluation[-1]["truck"][0]+=.22
        self.assertFalse(analyze(d)["checks"]["complete_swept_region"])
        d=stage()
        d.ticks[130]["sim_time"]+=.01
        with self.assertRaises(ValueError):
            analyze(d)


if __name__=="__main__":
    unittest.main()
