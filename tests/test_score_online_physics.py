import json
from pathlib import Path
import tempfile
import unittest

from scripts.demo.score_online_physics import score


class OfflinePhysicalTests(unittest.TestCase):
    def run_case(self, poses, task='u3', omit=False, contacts=0, events=()):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        folder = Path(directory.name)
        times = [(i+1)/60 for i in range(len(poses))]
        (folder/'evaluation.jsonl').write_text(''.join(
            json.dumps(dict(sim_time=t, position=p))+'\n' for t, p in zip(times, poses)))
        (folder/'events.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
        report = dict(task=task, scene='revisit' if task=='u3' else 'detour',
                      args=dict(omit_target=omit), dt=1/60, sim_seconds=times[-1],
                      contact_reports=contacts)
        output = score(folder, report)
        trace = [json.loads(line) for line in (folder/'clearance.jsonl').read_text().splitlines()]
        self.assertEqual([row['sim_time'] for row in trace], times)
        self.assertAlmostEqual(min(row['clearance_m'] for row in trace), output[1]['min_clearance_m'])
        self.assertEqual(score(folder, report), output)
        return output

    def test_identity_and_geometry(self):
        checks, metrics = self.run_case([(5.5, 5., 0.)]*70)
        self.assertTrue(all(checks.values()))
        self.assertAlmostEqual(metrics['target_clearance_m'], .58)
        checks, metrics = self.run_case([(2.6, 5., 0.)]*70)
        self.assertFalse(checks['physical_correct_cart'])

    def test_omitted_target_and_contact_audit(self):
        pose = (6.58,5.06,0.)
        checks, _ = self.run_case([pose]*70)
        self.assertFalse(checks['positive_physical_clearance'])
        checks, metrics = self.run_case([pose]*70, omit=True, contacts=3)
        self.assertTrue(checks['positive_physical_clearance'])
        self.assertFalse(checks['no_physical_contact'])
        self.assertIsNone(metrics['target_clearance_m'])
        self.assertNotIn('physical_correct_cart', checks)

    def test_outbound_transform_and_return(self):
        poses = [(4., t, 1.57079632679) for t in [0.]*10 + [2.]*88 + [.07]*63]
        events = [dict(sim_time=11/60, event='arrival', phase='outbound', goal=[2.,0.])]
        checks, metrics = self.run_case(poses, task='u2', events=events)
        self.assertTrue(all(checks.values()))
        self.assertAlmostEqual(metrics['outbound_errors_m'][0], 0.)
        self.assertAlmostEqual(metrics['return_error_m'], .07)
        self.assertAlmostEqual(metrics['physical_path_m'], 3.93)
