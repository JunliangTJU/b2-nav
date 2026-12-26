"""Coordinate and causality checks for the U1 video. No simulator or network."""
import io
from pathlib import Path
import unittest

import numpy as np
from PIL import ImageColor

from scripts.demo.render_online_slam import FREE, UNKNOWN, WALL, View, compose


class RenderSlamTests(unittest.TestCase):
    def test_occupancy_orientation_and_negative_origin(self):
        grid = np.array([[-1, 0, 100], [0, 100, -1]], dtype=np.int8)
        view = View((128, 128), (0., 0.), 32.)
        tile = view.background(grid, (-2., -1.), 1.)
        for row, col in np.ndindex(grid.shape):
            expected = {-1: UNKNOWN, 0: FREE, 100: WALL}[grid[row, col]]
            # +X is up, +Y is left. A ROS map row moves in positive X.
            position = (80 - 32*row, 112 - 32*col)
            self.assertEqual(view.point((col-1.5, row-.5)), position)
            self.assertEqual(tile.getpixel(position), ImageColor.getrgb(expected))

    def test_frame_must_not_use_a_future_grid(self):
        frames = [dict(sim_time=.4, map_id=1)]
        snapshots = [dict(sim_time=.5, map_id=1)]
        with self.assertRaisesRegex(ValueError, 'future'):
            next(compose(io.BytesIO(), Path('.'), 'SLAM', frames, snapshots))
