"""Synthetic local grids for route and evidence invariants; no warehouse geometry."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

from navigation.mission_traffic import current_hits, fuse, side_view
from navigation.observed_grid import ObservedGrid
from navigation.detour_planner import DetourPlanner


def snapshot(m):
    return ObservedGrid(m,dict(origin=[-2.,-5.,0.],resolution=.05,map_id=1,
                               width=m.shape[1],height=m.shape[0]))


class TrafficTests(unittest.TestCase):
    def test_behind_and_isolated_returns_rejected(self):
        d=SimpleNamespace(pose=[1.,0.,0.],reference=snapshot(np.zeros((200,250))),
            path=[[x,0.] for x in np.arange(-1.,8.,.05)],brake_at=None,
            policy=SimpleNamespace(scan_msg=None),vision=SimpleNamespace(mount=dict(translate=[.1,0,.65],pitch_deg=-20.),intrinsics=None))
        front=[[2.+i*.012,0.] for i in range(6)]
        rear=[[.85+i*.01,0.] for i in range(6)]
        side=[[2.,.78+i*.01] for i in range(6)]
        with patch('navigation.mission_traffic.observed_obstacles',
                   return_value=dict(scan=front+rear+side+[[4.1,.13]],depth=[])):
            hits=current_hits(d,dict(distance_to_image_plane=None))
        np.testing.assert_allclose(hits['scan'],front)

    def test_unknown_cannot_be_assumed_free(self):
        m=np.zeros((200,250),dtype=np.int8)
        m[:80,95:125]=100
        m[120:160,95:125]=100
        m[160:,95:125]=-1
        start=[.1,0.]
        goal=[7.3,0.]
        block=[3.5,0.]
        axis=np.array([1.,0.])
        open_grid=snapshot(m)
        self.assertTrue(DetourPlanner.live(open_grid).plan(start,goal,[]))
        grid=fuse(open_grid,[block],1.08)
        self.assertFalse(DetourPlanner.live(grid).plan(start,goal,[]))
        views=side_view(grid,start,goal,block,axis,[start])
        self.assertTrue(views)
        self.assertTrue(all(grid.component(start)[grid.cell(p)] for p in views))
        self.assertTrue(np.array_equal(grid.unknown,m<0))
        m[160:,95:125]=0
        grid=fuse(snapshot(m),[block],1.08)
        path=DetourPlanner.live(grid).plan(start,goal,[])
        self.assertEqual(path[-1],goal)
        self.assertGreater(grid.path_gap(path),0.)
        self.assertGreater(max(p[1] for p in path),3.)

    def test_next_view_must_continue_along_observed_branch(self):
        # The room beyond the side wall joins only behind the sensor. It
        # becomes a valid observation site once an opening is visible.
        m=np.full((190,250),100,dtype=np.int8)
        m[78:164,40:67]=0
        m[89:111,60:111]=0
        m[133:171,60:225]=0
        start=[2.95,0.,0.]
        goal=[8.,-2.]
        axis=np.array([1.,0.])
        views=[[.85,-.75,0.],start]
        def options():
            return side_view(snapshot(m),start,goal,[4.,-2.],axis,views)
        self.assertTrue(snapshot(m).component(start)[150,133])
        self.assertEqual(options(),[])
        m[95:145,97:110]=0
        self.assertTrue(options())

    def test_no_observed_exit(self):
        grid=snapshot(np.zeros((4,4)))
        self.assertEqual(side_view(grid,[0.,0.],[4.,0.],[2.,0.],np.array([1.,0.]),[[0.,0.]]),[])


class ScanTests(unittest.TestCase):
    def test_older_returns_dropped_before_nearest_hit(self):
        from sim.full_scan import fresh_points
        beam=np.array([[.82,0.,0.],[3.0,0.,0.],[1.,.1,0.]])
        stamps=np.array([0,9_200_000_000,9_100_000_000],np.uint64)
        np.testing.assert_equal(fresh_points(beam,stamps),beam[1:])
        with self.assertRaises(RuntimeError):
            fresh_points(beam,stamps[:1])

    def test_packed_rtx_wraparound(self):
        from sim.full_scan import relative_times
        words=(np.arange(4096)*31250 + (1<<32) - 35_000_000).astype('uint32')
        buf=words.view(np.uint64)
        pts=np.empty((2048,3))
        np.testing.assert_equal(relative_times(pts,buf),words[:2048])


class MissionHoldTests(unittest.TestCase):
    def vehicle(self):
        from navigation.mission_traffic import Traffic
        events=[]
        frame=dict(rendering_frame=100)
        ctx=SimpleNamespace(reference=object(),grid=object(),last_scan=-1.,phase='approach',
            policy=SimpleNamespace(scan_time=0.,stop=lambda why:why),path_id=7,
            rig=SimpleNamespace(camera=SimpleNamespace(get_current_frame=lambda **kw:frame)),
            vel=[0.,0.],path=[[.2*i,0.] for i in range(35)],step_index=2,brake_at=None,
            now=0.,pose=[0.,0.,0.],goal=[6.8,0.],event=lambda name,**kw:events.append(name))
        return ctx,Traffic(),events

    def test_no_resume_from_timeout_or_stale_scan(self):
        ctx,traffic,events=self.vehicle()
        hits=dict(scan=np.ones((10,2)),depth=np.zeros((0,2)))
        empty=dict(scan=np.zeros((0,2)),depth=np.zeros((0,2)))
        with patch('navigation.mission_traffic.current_hits',return_value=hits) as detect, \
             patch('navigation.mission_traffic.evidence',return_value={'clear':False}) as clear:
            self.assertEqual(traffic.monitor(ctx),'brake')
            detect.return_value=empty
            ctx.now=ctx.policy.scan_time=1.
            self.assertEqual(traffic.monitor(ctx),'brake')
            clear.return_value={'clear':True}
            for _ in range(5):
                self.assertEqual(traffic.monitor(ctx),'brake')
            self.assertEqual(events,['brake'])
            for dt in (1.1,1.2,1.3):
                ctx.now=ctx.policy.scan_time=dt
                traffic.monitor(ctx)
            self.assertEqual(events,['brake','resume'])
            self.assertIsNone(ctx.hazard)

    def test_persistent_keeps_approach(self):
        ctx,traffic,events=self.vehicle()
        hits=dict(scan=np.tile([3.,0.],(9,1)),depth=np.zeros((0,2)))
        with patch('navigation.mission_traffic.current_hits',return_value=hits), \
             patch.object(traffic,'detour',return_value='replan'):
            for t in (0.,1.,2.,3.,4.,4.4):
                ctx.now=ctx.policy.scan_time=t
                traffic.monitor(ctx)
        self.assertEqual(events,['brake','blocked'])
        self.assertEqual(traffic.original_goal,ctx.goal)
