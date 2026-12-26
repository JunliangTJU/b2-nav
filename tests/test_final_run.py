"""Non-network checks of the P4/P5 entry and distance metrics."""
from pathlib import Path
import ast
import unittest
import yaml
from scripts.demo.check_final_run import travel

ROOT=Path(__file__).resolve().parents[1]


class FinalRunTests(unittest.TestCase):
    def test_live_instruction_matches_evaluation_only_contract(self):
        tree=ast.parse((ROOT/'scripts/demo/run_online_nav.py').read_text())
        missions=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign)
                      and getattr(n.targets[0],'id',None)=='MISSIONS')
        spec=yaml.safe_load((ROOT/'configs/demos/final_missions.yaml').read_text())
        self.assertEqual({'warehouse_'+name:text for name,text in missions.items()},
                         {key:item['instruction'] for key,item in spec['missions'].items()})

    def test_distance_does_not_count_boundary_jitter_as_revisits(self):
        poses=[{'position':[x,0.,0.]} for x in (0.,.23,.26,.24,.50,.32,.16,0.)]
        ticks=[{'phase':'scout' if i<5 else 'approach'} for i in range(len(poses))]
        out=travel(ticks,poses)
        self.assertEqual(out['revisited_cells'],1)
        self.assertEqual(out['visited_cells'],2)
        self.assertAlmostEqual(out['search_and_scout_m'],.54)
        self.assertAlmostEqual(out['phase_distance_m']['approach'],.50)
        with self.assertRaises(ValueError):
            travel(ticks,poses[1:])
