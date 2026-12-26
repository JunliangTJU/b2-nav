"""In-memory physical logs for a single A-to-B traversal and a later robot crossing."""
from itertools import groupby
import json
import math
import unittest

from scripts.demo.encounter_report import Trace
from tests.test_moving_pass import fixture


def recording():
    # Reuse the simulated robot log layout, with an independent analytic
    # single-leg truck trace. The release happens after the truck has parked.
    d = fixture(release=9.2)
    d.result.update(tag="inc_oneway_20261223_001234_567890",
                    args=dict(incremental=True,shuttle=False,moving_pass=False,close_stop=True))
    spec = d.cfg["forklift_crossing"]
    a,b = spec["waypoints"]
    start = 31/60
    end = start+math.dist(a,b)/spec["speed_mps"]
    events = [dict(event="plan_ready",sim_time=.5,step=2)]
    d.result["forklift"] = dict(start_time=start,end_time=end,events=events,
                                contact_reports=0,finished_crossing=True,phase="parked")
    for row in d.evaluation:
        t = row["sim_time"]
        x = min(a[0],max(b[0],a[0]-(t-start)*spec["speed_mps"]))
        row["truck"] = [x,a[1],math.pi]
        row["truck_phase"] = "ready" if t<start else "crossing" if t<end else "parked"
    for key,group in groupby(d.evaluation,key=lambda r:r["truck_phase"]):
        if key!="ready":
            events.append(dict(event=key,sim_time=next(group)["sim_time"],step=2))
    return d


class OneWayEncounterTests(unittest.TestCase):
    def test_realistic_absent_metadata_and_fractional_last_step(self):
        trace = Trace.from_records(recording())
        report = trace.report()
        m = report["oneway"]
        self.assertTrue(m["passed"],m["checks"])
        self.assertEqual(m,trace.oneway())
        self.assertEqual(len(report["legs"]),1)
        self.assertEqual(report["truck_speed_mps"],.58)
        self.assertIsNone(report["truck_reported_wait_s"])
        self.assertEqual(report["truck_measured_wait_s"],0.)
        self.assertAlmostEqual(m["truck_distance_m"],4.61)
        self.assertAlmostEqual(m["truck_min_speed_mps"],.58)
        self.assertAlmostEqual(m["truck_max_speed_mps"],.58)
        self.assertAlmostEqual(m["truck_duration_s"],4.61/.58,delta=1/60)
        self.assertGreater(m["parked_hold_s"],0)
        self.assertLess(m["truck_parked_s"],m["resume_s"])
        self.assertLess(m["stationary_s"],m["resume_s"])
        self.assertLess(m["resumed_motion_s"],m["entry_s"])
        for k in ("entry_s","axis_crossing_s","exit_s"):
            self.assertEqual(m[k],report["encounters"][0]["passage"][k])
        self.assertNotIn("moving_pass",report)
        json.dumps(report,allow_nan=False)

    def test_wait_reverse_or_speed_change_fails_even_if_endpoint_unchanged(self):
        for offset,key in ((1,"no_wait"),(2,"no_reverse")):
            d=recording()
            d.evaluation[210]["truck"]=d.evaluation[210-offset]["truck"]
            report=Trace.from_records(d).report()
            self.assertFalse(report["oneway"]["checks"][key])
            self.assertFalse(report["oneway"]["checks"]["constant_speed"])
            self.assertFalse(report["oneway"]["passed"])
            if offset==1:
                self.assertAlmostEqual(report["truck_measured_wait_s"],1/60)
        d=recording()
        d.evaluation[210]["truck"][0]+=.002
        self.assertFalse(Trace.from_records(d).oneway()["checks"]["constant_speed"])

    def test_no_departure_after_parking_and_no_premature_completion(self):
        d=recording()
        d.evaluation[-1]["truck"][0]+=.02
        self.assertFalse(Trace.from_records(d).oneway()["checks"]["parked_at_b"])
        d=recording()
        d.result["forklift"]["end_time"]+=1/60
        self.assertFalse(Trace.from_records(d).oneway()["checks"]["clock"])
        d=recording()
        d.evaluation=d.evaluation[:390]
        d.ticks=d.ticks[:390]
        d.events=d.events[:1]
        self.assertFalse(Trace.from_records(d).report()["oneway"]["passed"])

    def test_missing_or_unrelated_brake_evidence_fails(self):
        d=recording()
        d.events[-1]["scan_time"]-=.2
        self.assertFalse(Trace.from_records(d).oneway()["checks"]["fresh_release"])
        d=recording()
        d.ticks[315]["command"][0]=.02
        self.assertFalse(Trace.from_records(d).oneway()["checks"]["zero_hold"])
        d=recording()
        d.events.clear()
        self.assertFalse(Trace.from_records(d).oneway()["checks"]["yield_and_resume"])
        d=recording()
        for r in d.evaluation[700:]:
            r["position"]=d.evaluation[699]["position"]
        self.assertFalse(Trace.from_records(d).oneway()["checks"]["occupied_strip"])


if __name__=="__main__":
    unittest.main()
