"""Offline tests for map-only instance re-observation."""
import io
import json
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from navigation.revisit_search import revisit_viewpoints
from perception.approach import ApproachMap


class RevisitTests(unittest.TestCase):
    def setUp(self):
        self.grid = np.full((100, 120), 254, np.uint8)
        self.target = [7., 5.]
        self.observed = [[4., 5., .18], [6.25, 5., 0.]]
        self.robot = [1.5, 1.5, 0.]

    def views(self, visited=None, clearance=.4):
        header = dict(resolution=.1, image="grid.pgm", origin=[0., 0., 0.],
                      free_thresh=.25, occupied_thresh=.65)
        pgm = b"P5\n120 100\n255\n" + np.flipud(self.grid).tobytes()
        load = Image.open
        with patch.object(Path, "read_text", return_value=json.dumps(header)), \
                patch.object(Image, "open", side_effect=lambda _: load(io.BytesIO(pgm))):
            views = revisit_viewpoints("map.yaml", self.robot, self.target, self.observed,
                                       visited or [], clearance=clearance)
        json.dumps(views, allow_nan=False)
        return views

    def test_views_face_target_and_prefer_successful_side(self):
        views = self.views()
        self.assertGreater(len(views), 2)
        self.assertEqual(views, self.views())
        self.assertLess(views[0]["view_error_rad"], .05)
        self.assertLess(views[0]["pose"][0], self.target[0])
        for i, candidate in enumerate(views):
            x, y, yaw = candidate["pose"]
            self.assertEqual(candidate["source"], "instance_memory")
            self.assertAlmostEqual(yaw, math.atan2(self.target[1]-y, self.target[0]-x))
            self.assertGreaterEqual(candidate["map_clearance_m"], .4)
            self.assertGreater(math.dist((x, y), self.observed[-1][:2]), .35)
            for earlier in views[:i]:
                self.assertGreaterEqual(math.dist((x, y), earlier["pose"][:2]), .65)

    def test_rotate_once_even_with_current_position_in_search_memory(self):
        self.robot = [5., 5., math.pi]
        current = self.robot[:2]
        candidate = self.views([current])[0]
        self.assertTrue(candidate["turn_in_place"])
        self.assertEqual(candidate["pose"], [5., 5., 0.])
        # Repeated attempts at the same position must force a new viewpoint.
        for v in self.views([current, current]):
            self.assertGreaterEqual(math.dist(v["pose"][:2], current), .65)
        self.robot = candidate["pose"]
        self.assertFalse(self.views([current])[0]["turn_in_place"])

    def test_visited_neighbourhood_excluded(self):
        first = self.views()[0]["pose"][:2]
        others = self.views([first, self.robot[:2]])
        self.assertTrue(others)
        self.assertTrue(all(math.dist(v["pose"][:2], first) >= .65 for v in others))

    def test_disconnected_room_beyond_a_visible_slit(self):
        # The camera sees through a 40 cm window, the inflated robot cannot pass.
        self.grid[:, 50:52] = 0
        self.grid[48:52, 50:52] = 254
        views = self.views()
        self.assertTrue(views)
        self.assertTrue(all(v["pose"][0] < 4.6 for v in views))
        self.grid[:, 50:52] = 0
        self.assertEqual(self.views(), [])

    def test_unknown_is_neither_traversable_nor_transparent(self):
        self.grid[:, 50:52] = 205
        self.assertEqual(self.views(), [])
        self.grid.fill(254)
        self.grid[50, 70] = 205
        self.assertEqual(self.views(), [])

    def test_allow_target_footprint_but_not_intervening_shelf(self):
        self.robot = [5., 5., math.pi]
        self.grid[46:54, 68:74] = 0
        view = self.views()[0]
        self.assertTrue(view["turn_in_place"])
        self.assertAlmostEqual(view["target_occupied_tail_m"], .2)
        self.grid[45:55, 63:64] = 0
        others = self.views()
        self.assertTrue(others)
        self.assertFalse(any(v["turn_in_place"] for v in others))

    def test_clearance_includes_wall_behind_robot(self):
        self.robot = [5., 5., math.pi]
        self.grid[:, 45:47] = 0
        self.assertEqual(self.views(), [])
        self.assertTrue(self.views(clearance=.18)[0]["turn_in_place"])

    def test_fail_closed_for_invalid_or_missing_memory(self):
        self.observed = []
        self.assertEqual(self.views(), [])
        self.target = [-1., 2.]
        self.assertEqual(self.views(), [])
        self.target = [math.nan, 2.]
        with self.assertRaises(ValueError):
            self.views()


class WarehouseRevisitTests(unittest.TestCase):
    def test_real_static_map_with_synthetic_observations(self):
        root = Path(__file__).resolve().parents[1]
        path = root / "outputs/maps/warehouse_revisit.yaml"
        robot = [2.08, 9.39, 1.4]
        target = [6.20, 5.08]
        history = [[3.62, 4.68, .33], [5.47, 4.93, .15]]
        views = revisit_viewpoints(path, robot, target, history, [robot[:2]])
        self.assertGreaterEqual(len(views), 3)
        self.assertLess(views[0]["view_error_rad"], .05)
        grid = ApproachMap.load(path, .4)
        for view in views:
            self.assertFalse(grid.occupied[grid.cell(view["pose"])])
            self.assertTrue(view["map_line_of_sight"])
            self.assertGreaterEqual(view["map_clearance_m"], .4)
            self.assertGreater(math.dist(view["pose"][:2], history[-1][:2]), .35)
        near = [4.16, 4.63, 2.62]
        rotate = revisit_viewpoints(path, near, target, history, [near[:2]])[0]
        self.assertTrue(rotate["turn_in_place"])
        self.assertEqual(rotate["pose"][:2], near[:2])
        self.assertAlmostEqual(rotate["pose"][2], math.atan2(.45, 2.04))


if __name__ == "__main__":
    unittest.main()
