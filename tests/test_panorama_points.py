"""Synthetic local observations only. No scene or prior run is loaded."""
from itertools import combinations
import json
import math
import unittest

import numpy as np

from navigation.observed_grid import ObservedGrid
from navigation.panorama_points import points, SEPARATION, REJECTED_DISTANCE, STOP_MARGIN


def observed(raw, origin=(0.,0.,0.)):
    return ObservedGrid(raw,dict(height=raw.shape[0],width=raw.shape[1],map_id=1,
        origin=origin,resolution=.05))


class PointTests(unittest.TestCase):
    def test_hall_and_branch_coverage(self):
        cells = np.full((240,300),-1,np.int8)
        cells[86:154,15:267]=0
        cells[10:230,85:135]=0
        grid = observed(cells)
        pose = [1.5,6.,0.]
        before = grid.safe.copy()
        out = points(grid,pose)
        self.assertEqual([p['id'] for p in out],list(range(1,13)))
        self.assertEqual(out,points(grid,pose))
        self.assertEqual(out,json.loads(json.dumps(out,allow_nan=False)))
        self.assertTrue(np.array_equal(before,grid.safe))
        xy = [p['xy'] for p in out]
        self.assertTrue(any(x>12 and abs(y-6.)<.2 for x,y in xy))
        self.assertTrue(any(5<x<9 and abs(y-6.)<.2 for x,y in xy))
        self.assertTrue(any(y<2 for x,y in xy))
        self.assertTrue(any(y>10 for x,y in xy))
        self.assertTrue(all(math.dist(a,b)>=SEPARATION for a,b in combinations(xy,2)))
        mask = grid.component(pose)
        for p in out:
            r,c = grid.cell(p['xy'])
            self.assertTrue(mask[r,c])
            self.assertEqual(p['clearance_m'],float(grid.clearance[r,c]))
            self.assertGreaterEqual(p['clearance_m'],grid.radius+STOP_MARGIN)
            self.assertAlmostEqual(p['distance_m'],math.dist(pose[:2],p['xy']))
            self.assertNotIn('yaw',p)
            self.assertNotIn('score',p)

    def test_disjoint_unknown_wall_and_thin_connection(self):
        for material in (-1,100):
            cells=np.zeros((150,250),np.int8)
            cells[:,105:130]=material
            cells[71:78,105:130]=0
            grid=observed(cells)
            pose=[1.,3.8,0.]
            # The tiny aperture is too narrow for the transit margin.
            self.assertTrue(grid.component(pose)[75,180])
            candidates=points(grid,pose)
            self.assertTrue(candidates)
            self.assertTrue(all(p['xy'][0]<5.25 for p in candidates))
            cells[53:96,105:130]=0
            self.assertTrue(any(p['xy'][0]>9. for p in points(observed(cells),pose)))

    def test_no_diagonal_shortcut(self):
        cells=np.full((160,160),-1,np.int8)
        cells[10:80,10:80]=0
        cells[80:150,80:150]=0
        out=points(observed(cells),[1.5,1.5,math.pi/4])
        self.assertTrue(out)
        self.assertTrue(all(x<4 and y<4 for x,y in (p['xy'] for p in out)))

    def test_current_session_exclusions_not_persistent(self):
        grid=observed(np.zeros((120,210),np.int8))
        pose=[1.,2.8,.3]
        initial=points(grid,pose)
        previous=initial[0]['xy']
        rejected=initial[-1]['xy']
        changed=points(grid,pose,visited=[[*previous,.4]],rejected=[dict(position=[*rejected,.6])])
        self.assertTrue(changed)
        self.assertTrue(all(math.dist(p['xy'],previous)>=SEPARATION for p in changed))
        self.assertTrue(all(math.dist(p['xy'],rejected)>=REJECTED_DISTANCE for p in changed))
        self.assertEqual(initial,points(grid,pose))

    def test_bend_is_reachable_without_known_straight_line(self):
        raw=np.full((180,190),-1,np.int8)
        raw[20:70,12:162]=0
        raw[20:160,120:162]=0
        grid=observed(raw)
        pose=[1.2,2.,0.]
        beyond=[p for p in points(grid,pose) if p['xy'][1]>6.]
        self.assertTrue(beyond)
        self.assertLess(grid.path_gap([pose[:2],beyond[0]['xy']]),0)
        self.assertTrue(grid.component(pose)[grid.cell(beyond[0]['xy'])])

    def test_local_frame_and_reorientation(self):
        cells=np.zeros((130,200),np.int8)
        g=observed(cells,(-5.,-3.,0.))
        pose=[0.,0.,0.]
        a=points(g,pose,limit=1)[0]
        b=points(g,[0.,0.,math.pi],limit=1)[0]
        self.assertGreater(a['xy'][0],4.)
        self.assertLess(b['xy'][0],-4.)
        shifted=observed(cells,(36.,-22.,0.))
        c=points(shifted,[41.,-19.,0.],limit=1)[0]
        np.testing.assert_allclose(np.array(c['xy'])-[41.,-19.],a['xy'],atol=.051)

    def test_empty_or_invalid(self):
        g=observed(np.zeros((55,55),np.int8))
        self.assertEqual(points(g,[1.,1.,0.],limit=0),[])
        self.assertEqual(points(g,[-.01,1.,0.]),[])
        self.assertEqual(points(g,[.01,.01,0.]),[])
        self.assertEqual(points(g,[math.nan,1.,0.]),[])
        self.assertEqual(points(observed(np.full((50,50),-1,np.int8)),[1.,1.,0.]),[])
        self.assertEqual(points(observed(np.zeros((28,28),np.int8)),[.7,.7,0.]),[])
