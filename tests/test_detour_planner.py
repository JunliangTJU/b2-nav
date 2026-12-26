"""CPU checks for continuous path safety and map-only replanning."""
import io
import json
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from navigation.detour_planner import DetourPlanner
from perception.approach import ApproachMap


def planner(pixels, clearance=.27, origin=(0., 0., 0.)):
    h, w = pixels.shape
    pgm = f"P5\n{w} {h}\n255\n".encode() + np.flipud(pixels).tobytes()
    cfg = dict(image="test.pgm", origin=origin, resolution=.1, free_thresh=.25)
    load = Image.open
    with patch.object(Path, "read_text", return_value=json.dumps(cfg)), \
            patch.object(Image, "open", side_effect=lambda _: load(io.BytesIO(pgm))):
        return DetourPlanner("test.yaml", clearance=clearance)


class DetourTests(unittest.TestCase):
    def setUp(self):
        self.pixels = np.full((100, 120), 254, np.uint8)
        self.start, self.goal = [2.11, 4.83], [10.17, 4.83]

    def test_mask_is_bottom_up_uninflated_and_ephemeral(self):
        self.pixels[21, 3] = 0
        self.pixels[41, 9] = 205
        p = planner(self.pixels, origin=(-2., -1., 0.))
        self.assertIsInstance(p.grid, ApproachMap)
        mask = p.mask([[1.04, 1.89], [-2.1, 1.], [np.nan, 1.], [1.04, 1.89]])
        self.assertEqual(mask.dtype, np.bool_)
        self.assertEqual(set(map(tuple, np.argwhere(mask))), {(21, 3), (41, 9), (28, 30)})
        mask[:] = True
        self.assertEqual(p.mask([]).sum(), 2)
        self.assertFalse(p.grid.occupied[28, 30])

    def test_long_segment_crossing_static_and_unknown(self):
        for value in (0, 205):
            with self.subTest(pixel=value):
                self.pixels[48, 63] = value
                p = planner(self.pixels)
                direct = [self.start, self.goal]
                self.assertFalse(p.valid(direct, []))
                self.assertFalse(p.intersects(direct, []))
                alternative = p.plan(self.start, self.goal, [])
                self.assertTrue(p.valid(alternative, []))
                self.assertEqual((alternative[0], alternative[-1]), (self.start, self.goal))

    def test_dynamic_segment_projection_and_endpoint_distances(self):
        p = planner(self.pixels)
        path = [[1., 3.], [1., 3.], [9., 3.]]
        self.assertTrue(p.intersects(path, [[5., 3.25]], margin=.25))
        self.assertFalse(p.intersects(path, [[5., 3.26]], margin=.25))
        self.assertTrue(p.intersects(path, [[9.1, 3.]]))
        self.assertFalse(p.intersects(path, [[10., 3.]]))
        self.assertTrue(p.intersects([[1., 3.]], [[1., 3.]]))
        self.assertFalse(p.intersects([], [[1., 3.]]))
        self.assertFalse(p.valid(path, [[7., 3.]]))
        self.assertFalse(p.valid(path, [[7., 3.24]]))
        self.assertTrue(p.valid(path, [[7., 3.5]]))

    def test_no_corner_cut_between_diagonal_obstacles(self):
        self.pixels.fill(0)
        self.pixels[20:35, 20:35] = 254
        self.pixels[35:50, 35:50] = 254
        p = planner(self.pixels, clearance=.01)
        a, b = [3.05, 3.05], [4.05, 4.05]
        self.assertFalse(p.valid([a, b], []))
        self.assertEqual(p.plan(a, b, []), [])

    def test_no_route_if_only_opening_is_too_narrow(self):
        p = planner(self.pixels)
        barrier = [[6.1, y] for y in np.arange(.02, 10., .05) if abs(y-5.) > .20]
        self.assertEqual(p.plan(self.start, self.goal, barrier), [])
        self.assertTrue(p.valid(p.plan(self.start, self.goal, []), []))

    def test_unsafe_endpoints_are_never_snapped_to_other_goals(self):
        p = planner(self.pixels)
        for endpoint in ([.1, 3.], [-.01, 3.], [12., 3.], [np.nan, 3.]):
            self.assertEqual(p.plan(self.start, endpoint, []), [])
            self.assertFalse(p.valid([self.start, endpoint], []))
        for endpoint in (self.start, self.goal):
            self.assertEqual(p.plan(self.start, self.goal, [endpoint]), [])
        self.assertEqual(p.plan(self.start, self.start, []), [self.start, self.start])
        for unusable in ([], None, [self.goal]):
            self.assertFalse(p.valid(unusable, []))

    def test_prefer_aisle_center_with_clear_endpoints(self):
        self.pixels[:, :27] = self.pixels[:, 47:] = 0
        p = planner(self.pixels)
        route = p.plan([3.2, 1.], [3.2, 9.], [])
        self.assertTrue(p.valid(route, []))
        self.assertAlmostEqual(route[len(route)//2][0], 3.7, delta=.15)


class UnlabelledWarehouseTests(unittest.TestCase):
    def test_obstruction_forces_new_route_and_clearing_restores_original(self):
        path = Path(__file__).resolve().parents[1] / "outputs/maps/warehouse_detour.yaml"
        p = DetourPlanner(path)
        start, goal = [4.38, 3.8], [4.49, 10.12]
        # An artificial transverse line of returns halfway between the two goals.
        mid = np.mean([start, goal], axis=0)
        wall = [[mid[0]+dx, mid[1]] for dx in np.linspace(-1.1, 1.1, 60)]
        original = p.plan(start, goal, [])
        self.assertTrue(p.valid(original, []))
        self.assertTrue(p.intersects(original, wall))
        self.assertFalse(p.valid(original, wall))
        route = p.plan(start, goal, wall)
        self.assertTrue(p.valid(route, wall))
        self.assertFalse(p.intersects(route, wall))
        self.assertEqual((route[0], route[-1]), (start, goal))
        self.assertGreater(sum(map(math.dist, route, route[1:])), 1.3 * math.dist(start, goal))
        self.assertEqual(p.plan(start, goal, []), original)
        json.dumps(route, allow_nan=False)

        # Verify the 1.2 m forward chords at every sample of this detour.
        xy = np.asarray(route)
        steps = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        self.assertLess(steps.max(), .10)
        arc = np.r_[0., np.cumsum(steps)]
        ahead = np.column_stack([np.interp(arc+1.2, arc, axis) for axis in xy.T])
        for point, lookahead in zip(xy, ahead):
            self.assertTrue(p.valid([point, lookahead], wall))


if __name__ == "__main__":
    unittest.main()
