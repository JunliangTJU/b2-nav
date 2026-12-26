"""Synthetic evidence for the independent two-leg detour scorer."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from scripts.demo import check_detour


CONFIG = dict(validation=dict(main_zone=[-.5, 2., .5, 4.]),
              forklift_crossing=dict(side_zone=[2., 2., 4., 4.], release_zone=[2., 5., 4., 6.]))


def recording(epoch=42.):
    origin, goal = [0., 0.], [0., 6.]
    plans = [dict(id=i, sim_time=epoch+t, source="NavFn", points=points, active_cells=n,
                  goal=points[-1], leg=leg) for i, (t, points, n, leg) in enumerate((
                      (.25, [origin, goal], 0, 1),
                      (3.5, [[0., 1.], [3., 1.], [3., 5.5], goal], 4, 1),
                      (12., [goal, origin], 0, 2)))]
    events = [dict(event="brake", sim_time=epoch+1., leg=1, goal=goal, plan_id=0, camera_frame=100),
              dict(event="blocked", sim_time=epoch+3.25, leg=1, goal=goal, old_plan_id=0,
                   cells=4, duration_s=2.25, samples=10, frame=109),
              dict(event="rerouted", sim_time=epoch+3.5, leg=1, goal=goal, plan_id=1),
              dict(event="cleared", sim_time=epoch+10.5, leg=1, observations=3, clear=True)]
    observed = [[.1*i, 3.] for i in range(4)]
    obs = [dict(leg=1, sim_time=epoch+1.+.25*i, scan_time=epoch+.98+.25*i, camera_frame=100+i,
                on_path=4, route_hits=observed, depth=observed) for i in range(10)]
    for i in range(3):
        clear = dict(clear=True, points=4, scan_clear=4, depth_clear=0, clear_points=4, hit_points=0,
                     scan_hits=0, depth_hits=0, clear_fraction=1.)
        obs.append(dict(leg=1, sim_time=epoch+10.+.25*i, scan_time=epoch+9.98+.25*i,
                        camera_frame=200+i, on_path=0, clearance=clear))
    stops = [dict(execution=dict(state="SUCCEEDED", nav2_status=4, goal=xy), actual=xy+[0.],
                  stop=dict(passed=True, translation_m=0., yaw_change_rad=0., motion_enabled=False,
                            last_cmd=[0., 0.], observation_s=1.)) for xy in (goal, origin)]
    samples, trajectory = [], []
    for i in range(73):
        t = i/4
        if t < 1:
            x, y = 0., t
        elif t <= 3.5:
            x, y = 0., .98 if t == 1. else 1.
        elif t < 5.:
            x, y = (t-3.5)*2., 1.
        elif t < 9.5:
            x, y = 3., t-4.
        elif t < 11.:
            x, y = 2.*(11.-t), 5.5 + (t-9.5)/3.
        else:
            x, y = 0., min(6., 18.-t)
        cmd = .25 if t < 1. or 3.5 < t < 11. or 12. < t < 18. else 0.
        tx = 2. if t < 2. or t >= 9.5 else 0.
        samples.append([t, x, y, 0., tx, 3., .6, cmd, 0.])
        trajectory.append([epoch+t, x, y, 0., 1 if t < 12 else 2, cmd, 0.])
    motion = [dict(event="blocked", sim_time=epoch+2., truck=[0., 3.]),
              dict(event="reversing", sim_time=epoch+9., robot=[3., 5.]),
              dict(event="returned", sim_time=epoch+9.5, truck=[2., 3.])]
    return dict(ok=True, detour=dict(plans=plans, trajectory=trajectory, events=events, observations=obs,
                                     obstacles=observed,
                                     probe=dict(origin=origin, destination=goal, stops=stops)),
                forklift_crossing=dict(start_time=epoch, samples=samples, passed=True, finished_crossing=True,
                                       min_clearance_m=.6, contact_reports=0, events=motion))


class DetourScoreTests(unittest.TestCase):
    def setUp(self):
        self.record = recording()
        self.d = self.record["detour"]
        self.truck = self.record["forklift_crossing"]

    def reject(self, name):
        result = check_detour.score(self.record, CONFIG)
        self.assertFalse(result["ok"])
        self.assertIn(name, result["failed"])

    def test_pass_independent_of_absolute_times(self):
        for epoch in (0., 16.45, 1700.):
            result = check_detour.score(recording(epoch), CONFIG)
            self.assertTrue(result["ok"], result["failed"])
            self.assertAlmostEqual(result["metrics"]["brake_coast_m"], .02)
            self.assertAlmostEqual(result["metrics"]["hold_s"], 2.)
            self.assertEqual(result["metrics"]["hold_displacement_m"], 0.)

    def test_intermediate_motion_despite_matching_endpoints(self):
        self.truck["samples"][9][1] += .02
        self.reject("stopped_before_replan")

    def test_dropped_physics_sample_and_nonzero_command(self):
        self.d["trajectory"][10][-2] = .01
        self.reject("stopped_before_replan")
        self.d["trajectory"][10][-2] = 0.
        del self.truck["samples"][9]
        self.reject("stopped_before_replan")

    def test_blockage_requires_distinct_sensor_evidence(self):
        self.d["observations"][3]["camera_frame"] -= 1
        self.reject("sustained_obstruction")

    def test_goal_switch_and_original_side_plan(self):
        self.d["plans"][1]["goal"] = [0., 6.2]
        self.reject("same_goal_reroute")
        self.d["plans"][0]["points"] = self.d["plans"][1]["points"]
        self.reject("initial_main_plan")

    def test_obstacle_must_explain_original_and_rerouted_paths(self):
        self.d["obstacles"] = [[8., 9.]]*4
        self.reject("reroute_avoids_observation")
        self.d["obstacles"] = [[0., 3.], [3., 3.], [.1, 3.], [.2, 3.]]
        self.reject("reroute_avoids_observation")

    def test_side_abandonment_even_when_odom_and_events_claim_passage(self):
        self.truck["samples"][28][1] = 1.
        self.reject("side_traversal")

    def test_release_only_after_actual_passage(self):
        self.truck["events"][1]["sim_time"] -= 2.
        self.reject("truck_held_until_release")

    def test_clear_event_cannot_substitute_for_observations(self):
        self.d["observations"][-2]["clearance"]["depth_hits"] = 1
        self.reject("sensor_confirmed_clear")

    def test_sensor_confirmation_must_follow_withdrawal(self):
        self.truck["events"][-1]["sim_time"] += .75
        self.reject("sensor_confirmed_clear")

    def test_return_plan_without_traversal(self):
        self.truck["samples"][60][1] = 3.
        self.reject("return_main")

    def test_contact_or_nonpositive_clearance(self):
        self.truck["contact_reports"] = 1
        self.reject("physical_clearance")
        self.truck["contact_reports"] = 0
        self.truck["samples"][30][6] = 0.
        self.reject("physical_clearance")

    def test_report_status_alone_does_not_certify_stop(self):
        self.d["probe"]["stops"][0]["stop"]["last_cmd"] = [.1, 0.]
        self.reject("two_verified_stops")

    def test_full_second_required_at_both_stops(self):
        for stop in self.d["probe"]["stops"]:
            with patch.dict(stop["stop"], observation_s=.99):
                self.reject("two_verified_stops")
            with patch.dict(stop["stop"], observation_s=1.-1.e-10):
                self.assertTrue(check_detour.score(self.record, CONFIG)["ok"])

    def test_short_hold_even_with_zero_commands(self):
        # Compress every clock proportionally, keeping frame counts consistent.
        d, f = self.d, self.truck
        for row in d["trajectory"]:
            row[0] = (row[0]-42.)*.4+42.
        for row in f["samples"]:
            row[0] *= .4
        for row in d["events"] + d["observations"] + d["plans"] + f["events"]:
            for key in ("sim_time", "scan_time"):
                if key in row:
                    row[key] = (row[key]-42.)*.4+42.
        d["events"][1]["duration_s"] *= .4
        self.reject("stopped_before_replan")

    def test_cli_writes_both_success_and_failure(self):
        for report, status in ((self.record, 0), ({"ok": False}, 1)):
            stdout = StringIO()
            with patch.object(Path, "read_text", side_effect=[json.dumps(report), json.dumps(CONFIG)]), \
                    patch.object(Path, "write_text", autospec=True) as write, redirect_stdout(stdout):
                self.assertEqual(check_detour.main(["sample"]), status)
            output, payload = write.call_args.args
            self.assertEqual(output, check_detour.RUNS / "sample_detour_check.json")
            self.assertEqual(json.loads(payload), json.loads(stdout.getvalue()))


if __name__ == "__main__":
    unittest.main()
