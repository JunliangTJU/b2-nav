import math
from pathlib import Path
import tempfile
import unittest
import numpy as np
from PIL import Image
from navigation.search import MapObservationPlanner, SearchMemory


class ActiveSearchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        a = np.full((80,80),255,np.uint8)
        a[0,:]=a[-1,:]=a[:,0]=a[:,-1]=0
        a[20:60,39:41]=0
        Image.fromarray(a).save(self.root/'map.pgm')
        (self.root/'map.yaml').write_text('image: map.pgm\nresolution: 0.1\norigin: [0,0,0]\nfree_thresh: 0.25\n')
        self.planner=MapObservationPlanner(self.root/'map.yaml',.22,[.5,7.5,.5,7.5],math.pi/2)

    def test_view_coverage_does_not_pass_through_wall(self):
        cells=self.planner.visible_cells([2,4,0])
        self.assertTrue(cells)
        self.assertTrue(all(x<16 for x,y in cells if 8<=y<24))

    def test_goal_is_reachable_and_memory_excludes_visited_positions(self):
        pose=[2,2,math.pi/2];self.planner.mark_observed(pose)
        first=self.planner.next_goal(pose,[pose[:2]])
        self.assertIsNotNone(first)
        self.assertEqual(self.planner.labels[self.planner.grid.cell(first['pose'])],
                         self.planner.labels[self.planner.grid.cell(pose)])
        second=self.planner.next_goal(pose,[pose[:2],first['pose'][:2]])
        self.assertIsNotNone(second)
        self.assertGreaterEqual(np.linalg.norm(np.array(first['pose'][:2])-second['pose'][:2]),1.2)

    def test_exhausted_positions_do_not_produce_a_goal(self):
        visited=[[x,y] for x in np.arange(.5,7.6,.3) for y in np.arange(.5,7.6,.3)]
        self.assertIsNone(self.planner.next_goal([2,2,0],visited))

    def test_negative_observation_is_retained_before_discovery(self):
        m=SearchMemory()
        frames=[{'rendering_frame':i,'matches':[]} for i in (1,2,3)]
        m.observe([2,2,0],frames,False,1)
        self.assertFalse(m.data['target_discovered'])
        frames=[{'rendering_frame':i,'matches':[{'category':'dolly','position':[3,4,.5]}]} for i in (4,5,6)]
        m.observe([3,2,0],frames,True,2)
        self.assertTrue(m.data['target_discovered'])
        self.assertEqual(m.data['discovery_observation_index'],1)
        self.assertEqual(m.data['observations'][0]['candidate_counts'],[0,0,0])
        self.assertEqual(len(m.data['observations'][1]['target_candidates']),3)

if __name__=='__main__':unittest.main()
