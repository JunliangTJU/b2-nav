"""Second-station parking restrictions in arbitrary local coordinate frames."""
import math
import unittest
from unittest.mock import patch

import numpy as np

from navigation.observed_grid import ObservedGrid
from navigation.panorama_brain import parse
from navigation.staging import (ARRIVAL_M, STOP_RESERVE_M, StagingMixin,
    estimate_band, margin, options)


def free_grid():
    raw=np.zeros((180,180),np.int8)
    raw[:5,:]=-1
    return ObservedGrid(raw,dict(height=180,width=180,map_id=1,
        resolution=.05,origin=[-4.5,-4.5,0.]))


def synthetic(angle, origin):
    n=np.array([math.cos(angle),math.sin(angle)])
    axis=np.array([-n[1],n[0]])
    pts=np.array([origin+n*x+axis*y for x in np.linspace(-.42,.42,15)
                  for y in np.linspace(-1.,1.,40)])
    parked=origin-1.8*n
    return n,axis,parked,[pts,pts+.002,pts-.002]


class StagingTests(unittest.TestCase):
    def test_rotation_translation_and_unsigned_axis(self):
        g=free_grid()
        for angle in (0.,.43,math.pi/2,-2.34):
            with self.subTest(angle=angle):
                origin=np.array([.33,-.11])
                n,axis,parked,clouds=synthetic(angle,origin)
                band=estimate_band(g,clouds,parked)
                self.assertGreater(n@band['normal'],.99)
                self.assertLess(margin(band,origin+2.4*axis),0.)
                self.assertLess(margin(band,origin-2.4*axis),0.)
                self.assertGreater(margin(band,origin+1.5*n),.3)
                self.assertGreater(margin(band,parked),0.)

    def test_three_consistent_observations_required(self):
        grid=free_grid()
        n,_,parked,clouds=synthetic(.3,np.zeros(2))
        for bad in (clouds[:2],clouds[:2]+[clouds[-1]+n], [np.zeros((99,2))]*3):
            with self.assertRaises(ValueError):
                estimate_band(grid,bad,parked)

    def test_aisle_can_be_crossed_but_not_used_for_parking(self):
        grid=free_grid()
        original=grid.clearance.copy()
        for angle in (0.,.65,1.51,2.4):
            n,t,parked,clouds=synthetic(angle,np.zeros(2))
            band=estimate_band(grid,clouds,parked)
            memory=dict(observed_poses=[[*list(parked+1.6*t),0]],position=list(parked-.3*t))
            pose=[*parked,0.]
            choices=options(grid,pose,memory,band,[])
            self.assertGreaterEqual(len(choices),2)
            for c in choices:
                self.assertGreater(np.dot(c['xy'],n),0.)
                self.assertGreaterEqual(margin(band,c['xy']),STOP_RESERVE_M)
                self.assertGreater(margin(band,c['xy']-ARRIVAL_M*n),.10)
                self.assertGreater(grid.path_gap([parked,c['xy']]),0.)
            other=options(grid,pose,memory,band,[choices[0]['xy']])
            self.assertTrue(all(math.dist(c['xy'],choices[0]['xy'])>.55 for c in other))
            self.assertTrue(np.array_equal(original,grid.clearance))
            with self.assertRaises(ValueError):
                parse('{"point_id":99,"yaw_deg":0,"reason":"invented"}',choices)
            with self.assertRaises(ValueError):
                parse('{"point_id":1,"yaw_deg":190,"reason":"bad yaw"}',choices)
            with patch.object(grid,'component',return_value=np.zeros_like(grid.safe)):
                self.assertEqual(options(grid,pose,memory,band,[]),[])

    def test_early_turn_not_allowed(self):
        d=object.__new__(StagingMixin)
        d.vision=type('V',(),dict(kind='single'))()
        d.phase='search'
        d.stage_band=dict(normal=[1.,0.],origin=[0.,0.],half_width_m=.7)
        d.pose=[.6,1.,0.]
        self.assertLess(d.tolerance(),0.)
        d.pose=[1.,1.,0.]
        self.assertEqual(d.tolerance(),ARRIVAL_M)
