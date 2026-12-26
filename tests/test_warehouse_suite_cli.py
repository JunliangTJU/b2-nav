"""Warehouse demo CLI tests without simulator or network access."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import run_warehouse_demo_suite as suite


class WarehouseSuiteCliTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {'VLM_API_KEY': 'api-test-key', 'DEEPSEEK_API_KEY': ''})
        env.start()
        self.addCleanup(env.stop)

    def command(self, *argv):
        args = suite.parse_args(list(argv))
        return suite.case_command(args, suite.CASES[0], 'test_pallet')

    def test_default_uses_generic_api_and_ppo_v2(self):
        cmd = self.command()
        self.assertEqual(cmd[cmd.index('--vlm-backend') + 1], 'api')
        self.assertEqual(cmd[cmd.index('--api-model') + 1], 'gpt-4o-mini')
        self.assertEqual(cmd[cmd.index('--controller') + 1], 'ppo')
        self.assertEqual(cmd[cmd.index('--ppo-policy') + 1],
                         'outputs/training/jetbot_ppo/jetbot_16g_v2_run01/exported/policy.pt')
        self.assertNotIn('api-test-key', ' '.join(cmd))

    def test_api_requires_key_before_process_start(self):
        with patch.dict(os.environ, {'VLM_API_KEY': '  ', 'DEEPSEEK_API_KEY': ''}), \
                redirect_stderr(io.StringIO()) as err, \
                patch.object(suite.Path, 'mkdir') as mkdir, patch.object(suite.subprocess, 'Popen') as proc:
            with self.assertRaises(SystemExit) as result:
                suite.main(['--vlm-backend', 'api'])
        self.assertEqual(result.exception.code, 2)
        self.assertIn('VLM_API_KEY', err.getvalue())
        mkdir.assert_not_called()
        proc.assert_not_called()

    def test_deepseek_requires_key_before_process_start(self):
        with patch.dict(os.environ, {'VLM_API_KEY': '', 'DEEPSEEK_API_KEY': '  '}), \
                redirect_stderr(io.StringIO()) as err, \
                patch.object(suite.Path, 'mkdir') as mkdir, patch.object(suite.subprocess, 'Popen') as proc:
            with self.assertRaises(SystemExit) as result:
                suite.main(['--vlm-backend', 'deepseek'])
        self.assertEqual(result.exception.code, 2)
        self.assertIn('DEEPSEEK_API_KEY', err.getvalue())
        mkdir.assert_not_called()
        proc.assert_not_called()

    def test_backend_and_control_overrides(self):
        with patch.dict(os.environ, {'DEEPSEEK_API_KEY': 'test-deepseek-key'}):
            cmd = self.command('--vlm-backend', 'deepseek', '--deepseek-model', 'test-flash', '--controller', 'rpp')
        self.assertEqual(cmd[cmd.index('--vlm-backend') + 1], 'deepseek')
        self.assertEqual(cmd[cmd.index('--deepseek-model') + 1], 'test-flash')
        self.assertEqual(cmd[cmd.index('--controller') + 1], 'rpp')
        self.assertNotIn('api-test-key', ' '.join(cmd))
        cmd = self.command('--vlm-backend', 'qwen', '--ppo-policy', 'v1/exported/policy.pt')
        self.assertEqual(cmd[cmd.index('--vlm-backend') + 1], 'qwen')
        self.assertEqual(cmd[cmd.index('--ppo-policy') + 1], 'v1/exported/policy.pt')

    def test_suite_passes_only_selected_key_and_records_api_model(self):
        keys = {'DEEPSEEK_API_KEY': 'official-test', 'VLM_API_KEY': 'api-test',
                'VLN_GATEWAY_TOKEN': 'stale-token'}
        for backend, selected in [('api', 'VLM_API_KEY'), ('deepseek', 'DEEPSEEK_API_KEY'), ('qwen', None)]:
            with self.subTest(backend=backend), TemporaryDirectory() as temp, \
                    patch.object(suite, 'ROOT', Path(temp)), patch.dict(os.environ, keys), \
                    patch.object(suite.subprocess, 'Popen') as proc, redirect_stdout(io.StringIO()) as out:
                proc.return_value.wait.return_value = 1
                suite.main(['--prefix', 'check', '--case', 'pallet', '--vlm-backend', backend,
                            '--api-model', 'test-api-model'])
                cmd = proc.call_args.args[0]
                env = proc.call_args.kwargs['env']
                raw = (Path(temp) / 'outputs/runs/demo_suite/check/summary.json').read_text()
                for key, fake in keys.items():
                    self.assertEqual(env.get(key), fake if key == selected else None)
                    self.assertNotIn(fake, repr(cmd) + raw + out.getvalue())
                entry = json.loads(raw)[0]
                self.assertEqual(entry['vlm_backend'], backend)
                if backend == 'api':
                    self.assertEqual(cmd[cmd.index('--api-model') + 1], 'test-api-model')
                    self.assertEqual(entry['api_model'], 'test-api-model')
                else:
                    self.assertNotIn('--api-model', cmd)
                    self.assertNotIn('api_model', entry)


if __name__ == '__main__':
    unittest.main()
