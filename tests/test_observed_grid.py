"""Regression tests for online-only maps and observation selection."""
import math
import unittest
import numpy as np
from navigation.observed_grid import ObservedGrid
from navigation.online_search import Views


def live(cells, origin=(-2.,-2.,0.)):
    h,w = cells.shape
    return ObservedGrid(cells,dict(resolution=.05,origin=origin,height=h,width=w,map_id=1))


class GridTests(unittest.TestCase):
    def test_unknown_footprint_and_interior(self):
        raw = np.zeros((80,120),np.int8)
        path = [[-1.,0.],[2.,0.]]
        self.assertGreater(live(raw).path_gap(path),0.)
        raw[41,52] = -1
        self.assertLess(live(raw).path_gap(path),0.)
        raw[41,52] = 100
        self.assertLess(live(raw).path_gap(path),0.)
        self.assertLess(live(raw).path_gap([[-2.,0.]]),0.)

    def test_expansion(self):
        raw = np.zeros((80,120),np.int8)
        raw[30:50,70:85] = 100
        expanded = np.pad(raw,((20,0),(60,0)),constant_values=-1)
        a,b = live(raw),live(expanded,(-5.,-3.,0.))
        for xy in [[.03,.08],[1.67,.07],[1.13,-.19]]:
            self.assertAlmostEqual(a.path_gap([xy]),b.path_gap([xy]),places=5)
        self.assertTrue(a.short_goals([0.,0.,0.]))
        for goal in b.short_goals([0.,0.,0.]):
            self.assertGreater(b.path_gap([[0.,0.],goal]),0.)

    def test_no_path_across_unknown(self):
        raw = np.zeros((80,120),np.int8)
        raw[:,54:60] = -1
        grid = live(raw)
        self.assertIsNone(grid.propose([3.,0.],[0.,0.,0.]))
        self.assertFalse(grid.component([0.,0.,0.])[35,77])
        self.assertFalse(live(np.full_like(raw,-1)).short_goals([0.,0.,0.]))

    def test_camera_occlusion_and_unseen_frontiers(self):
        raw = np.full((120,170),-1,np.int8)
        raw[3:116,4:142] = 0
        grid = live(raw,(-2.,-3.,0.))
        pose = [0.,0.,0.]
        views = Views()
        k = np.array([[80,0,80],[0,80,60],[0,0,1]],float)
        depth = np.full((120,160),5.)
        depth[:,100:] = 2.
        views.observe(pose,depth,k,dict(translate=[0.,0.,.65]),
                      dict(candidates=[],forklifts=[],xy=None))
        choices,frontiers = views.rank(grid,pose,None)
        self.assertEqual(len(views.edges),1)
        self.assertGreater(frontiers,0)
        self.assertTrue(choices)
        for opt in choices:
            self.assertTrue(math.isfinite(opt['yaw']))
            self.assertTrue(grid.component(pose)[grid.cell(opt['xy'])])
        self.assertNotIn((-1,0),views.seen)
