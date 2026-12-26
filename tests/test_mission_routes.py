"""CPU geometry tests using in-memory ROS trinary maps."""
import io
import json
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import yaml

from sim.mission_forklift import MissionForkliftMotion
from sim.mission_routes import _astar, verify_routes


class MissionRouteTests(unittest.TestCase):
    def setUp(self):
        self.grid = np.full((120, 120), 254, dtype=np.uint8)
        self.crossing = dict(mode="revisit", waypoints=[[8., 6.], [2., 6.]],
                             size=[1.9, .7, 1.2], trigger_zone=[4., 3., 6., 4.])
        self.stops = [[5., 2.], [5., 10.], [5.3, 2.]]
        self.config = dict(scene=dict(spawn=[5., 1., .05]), forklift_crossing=self.crossing,
                           validation=dict(stations=self.stops),
                           warehouse_props=[dict(id="a", category="dolly", position=[6., 2., 0.]),
                                            dict(id="b", category="dolly", position=[3., 2., 0.])])

    def verify(self):
        # Bottom-up geometry becomes top-down bytes in the PGM.
        pgm = b"P5\n120 120\n255\n" + np.flipud(self.grid).tobytes()
        header = dict(resolution=.1, image="test.pgm", origin=[0., 0., 0.],
                      free_thresh=.25, occupied_thresh=.65, negate=0)
        load = Image.open
        with patch.object(Path, "read_text", return_value=json.dumps(header)), \
                patch.object(Image, "open", side_effect=lambda _: load(io.BytesIO(pgm))):
            result = verify_routes(self.config, "map.yaml")
        json.dumps(result, allow_nan=False)
        return result

    def detour(self):
        self.crossing.update(mode="detour", waypoints=[[7.5, 6.], [5., 6.]],
                             side_zone=[0., 4., 3., 7.], release_zone=[0., 8.5, 12., 9.5])
        self.config["validation"]["main_zone"] = [4., 4.5, 6., 7.5]
        self.grid[40:80, 30:40] = 0      # Island separates the side aisle.
        self.grid[40:55, 60:] = 0
        self.grid[65:80, 60:] = 0       # Recess on the right holds the forklift.

    def test_revisit_counts_both_parked_poses(self):
        result = self.verify()
        self.assertTrue(result["ok"], result["failed"])
        self.assertEqual(result["metrics"]["nearest_carts"], ["a", "a"])
        self.assertEqual(result["routes"]["first"][0], [5., 1.])
        self.assertEqual(result["routes"]["return"][-1], self.stops[-1])
        self.assertNotIn("detour", result["routes"])
        self.grid[50:70, :40] = self.grid[50:70, 60:] = 0
        self.crossing["waypoints"][1][0] = 5.
        self.assertIn("second_with_truck_at_b", self.verify()["failed"])

    def test_different_cart_and_stop_in_sweep(self):
        self.stops[-1] = [4., 2.]
        result = self.verify()
        self.assertTrue(result["checks"]["revisit_near_first"])
        self.assertIn("same_cart", result["failed"])
        self.stops[-1] = [5., 6.]
        self.assertIn("stops_clear_of_sweep", self.verify()["failed"])

    def test_detour_from_trigger_then_restore_main(self):
        self.detour()
        result = self.verify()
        self.assertTrue(result["ok"], result["failed"])
        routes = result["routes"]
        self.assertEqual(routes["detour"][-1], routes["second"][-1])
        i = routes["second"].index(result["metrics"]["replan_xy_m"])
        self.assertEqual(routes["second"][:i+1], routes["detour"][:i+1])
        self.assertLess(min(p[0] for p in routes["detour"]), 3.)
        self.assertGreater(result["metrics"]["lengths_m"]["detour"],
                           result["metrics"]["lengths_m"]["second"])
        self.assertAlmostEqual(result["metrics"]["sweep_static_gap_m"], .05)

    def test_unintended_right_hand_bypass(self):
        self.detour()
        self.grid[:, 100:] = 254
        result = self.verify()
        self.assertTrue(result["checks"]["main_blocked"])
        self.assertIn("side_required_when_blocked", result["failed"])

    def test_unknown_seals_side_aisle(self):
        self.detour()
        self.grid[60, :30] = 205
        result = self.verify()
        self.assertTrue(result["checks"]["second_reachable"])
        self.assertIn("detour_reachable", result["failed"])

    def test_forks_hit_static_obstacle_and_missed_crossing(self):
        self.grid[59, 89] = 0   # Within 5 cm of the right fork tip.
        self.assertIn("sweep_clear", self.verify()["failed"])
        self.grid.fill(254)
        self.crossing["waypoints"] = [[9., 6.], [7., 6.]]
        self.assertIn("second_intersects_sweep", self.verify()["failed"])

    def test_no_corner_cutting(self):
        self.assertEqual(_astar(np.array([[0, 1], [1, 0]]), (0, 0), (1, 1)), [])
        self.assertEqual(len(_astar(np.array([[0, 1], [0, 0]]), (0, 0), (1, 1))), 3)

    def test_trigger_requires_displacement_and_zone(self):
        self.detour()
        self.crossing["min_travel_m"] = 3.
        result = self.verify()
        self.assertIsNone(result["metrics"]["trigger_xy_m"])
        self.assertIn("trigger_before_crossing", result["failed"])
        self.assertFalse(result["routes"]["detour"])

    def test_release_requires_northbound_passage(self):
        self.detour()
        self.crossing["release_zone"] = [0., 4.25, 3., 5.]
        self.assertIn("release_after_side", self.verify()["failed"])


class WarehouseMapTests(unittest.TestCase):
    def check_scene(self, mode):
        root = Path(__file__).resolve().parents[1]
        scene = root / "configs/scenes/demos" / f"warehouse_{mode}.yaml"
        config = yaml.safe_load(scene.read_text(encoding="utf-8"))
        result = verify_routes(config, root / config["scene"]["map"])
        self.assertTrue(result["ok"], result["failed"])
        json.dumps(result, allow_nan=False)
        routes, metrics = result["routes"], result["metrics"]
        self.assertGreater(metrics["sweep_static_gap_m"], 0.)
        stops = config["validation"]["stations"]
        self.assertEqual(routes["first"][0], config["scene"]["spawn"][:2])
        for key, stop in zip(("first", "second", "return"), stops):
            self.assertEqual(routes[key][-1], stop)
        # Exercise the CPU state machine on the reference geometry. Artificial
        # timestamps only order its events. These are not recorded robot times.
        crossing = config["forklift_crossing"]
        motion = MissionForkliftMotion(crossing)
        path = routes.get("detour", routes["second"])
        now = 0.
        for i, point in enumerate(path):
            if i:
                now += math.dist(path[i-1], point) / .35
            motion.advance(now, step=2, robot=[*point, 0.], has_plan=True)
        events = {e["event"]: e for e in motion.data["events"]}
        self.assertEqual(events["crossing"]["robot"][:2], metrics["trigger_xy_m"])
        self.assertGreaterEqual(metrics["trigger_displacement_m"], crossing["min_travel_m"])
        self.assertAlmostEqual(events["crossing"]["travel_m"], metrics["trigger_displacement_m"])
        return result, events

    def test_warehouse_revisit(self):
        result, events = self.check_scene("revisit")
        self.assertIn("parked", events)
        self.assertEqual(result["metrics"]["nearest_carts"], ["east_cart", "east_cart"])

    def test_warehouse_detour(self):
        result, events = self.check_scene("detour")
        metrics = result["metrics"]
        self.assertIn("returned", events)
        self.assertEqual(events["side_entered"]["robot"][:2], metrics["side_xy_m"])
        self.assertEqual(events["reversing"]["robot"][:2], metrics["release_xy_m"])
        self.assertGreater(metrics["lengths_m"]["detour"], metrics["lengths_m"]["second"])
        self.assertEqual(result["routes"]["detour"][-1], result["routes"]["second"][-1])


if __name__ == "__main__":
    unittest.main()
