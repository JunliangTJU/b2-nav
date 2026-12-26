import math
import unittest
from types import SimpleNamespace

from navigation.slam_probe import MappingDrive


def scan(sec, r):
    header = SimpleNamespace(stamp=SimpleNamespace(sec=sec,nanosec=0))
    return SimpleNamespace(header=header, range_min=.05, range_max=30., angle_min=0.,
                           angle_increment=math.tau/360.,ranges=[r]*360)


class MappingDriveTests(unittest.TestCase):
    def test_blocks_missing_and_stale_inputs(self):
        d = MappingDrive()
        good = dict(map_pose=[0.,0.,0.])
        self.assertEqual(d.step(0,good),(0,0))
        d.laser(scan(0,4.))
        self.assertEqual(d.step(0,good),(0,0))
        d.laser(scan(1,4.))
        self.assertGreater(d.step(1,good)[0],0)
        self.assertEqual(d.step(1.1,dict(map_pose=None)),(0,0))
        self.assertEqual(d.interlock,'localization')
        self.assertEqual(d.step(1.4,good),(0,0))
        self.assertEqual(d.interlock,'laser')

    def test_obstacle_turn_and_return_using_slam(self):
        d = MappingDrive()
        def tick(t,x,yaw=0.,r=4.):
            d.laser(scan(t,r))
            return d.step(t,dict(map_pose=[x,0.,yaw]))
        tick(0,0.)
        self.assertGreater(tick(1,.2)[0],0)
        self.assertEqual(tick(2,2.,r=.85),(0,0))
        self.assertEqual(d.phase,'turn')
        self.assertGreater(tick(3,2.)[1],0)
        self.assertEqual(tick(4,2.,math.pi),(0,0))
        self.assertGreater(tick(5,1.9,math.pi)[0],0)
        self.assertEqual(tick(6,.05,math.pi),(0,0))
        self.assertEqual(d.phase,'finish')
