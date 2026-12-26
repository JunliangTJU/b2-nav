"""不连接 DeepSeek，覆盖本地转发、启动器及多步执行门槛。"""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from brain import NavigationAgent
from brain.mission import Mission
from scripts import run_language_navigation as runner
from vlm.client import InferenceClient

PALLET = dict(action='approach_and_stop', target_color=None, target_category='pallet',
              target_description='空木托盘')
BOX = dict(action='approach_and_stop', target_color='purple', target_category='box',
           target_description='紫色箱子')


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.runs = Path(directory.name) / 'outputs/runs/navigation'
        self.runs.mkdir(parents=True)
        root = patch.object(runner, 'ROOT', Path(directory.name))
        root.start()
        self.addCleanup(root.stop)
        env = patch.dict(os.environ, {
            'VLM_API_KEY': 'api-test-key',
            'DEEPSEEK_API_KEY': 'offline-fake-key',
        })
        env.start()
        self.addCleanup(env.stop)
        self.argv = ['--instruction', '去空木托盘旁边停下', '--tag', 'test']

    def test_default_api_v2_and_explicit_baselines(self):
        args = runner.parse_args(self.argv)
        self.assertEqual((args.vlm_backend, args.controller), ('api', 'ppo'))
        self.assertEqual(args.api_model, 'gpt-4o-mini')
        self.assertIn('/jetbot_16g_v2_run01/', args.ppo_policy)
        for extra in [['--controller', 'rpp'], ['--ppo-policy', 'v1/exported/policy.pt']]:
            opts = runner.parse_args(self.argv + extra)
            cmd = runner.navigation_command(opts, 'http://127.0.0.1:8008', 'test')
            self.assertEqual(cmd[cmd.index(extra[0]) + 1], extra[1])

    def test_headless_with_recording(self):
        opts = runner.parse_args(self.argv + ['--multi-step', '--headless', '--record', 'test.mp4'])
        cmd = runner.navigation_command(opts, 'http://127.0.0.1:8008', 'test')
        self.assertIn('--headless', cmd)
        self.assertIn('--multi-step', cmd)
        self.assertEqual(cmd[cmd.index('--record') + 1], 'test.mp4')
        self.assertFalse(runner.parse_args(self.argv).headless)

    def test_missing_key_fails_before_launch(self):
        with patch.dict(os.environ, {'DEEPSEEK_API_KEY': '   '}), redirect_stderr(StringIO()) as output:
            with self.assertRaises(SystemExit):
                runner.parse_args(self.argv + ['--vlm-backend', 'deepseek'])
        self.assertIn('DEEPSEEK_API_KEY', output.getvalue())
        self.assertFalse(list(self.runs.iterdir()))

    def test_deepseek_gateway_including_visual_request(self):
        args = runner.parse_args(self.argv + ['--vlm-backend', 'deepseek'])
        folder = self.runs / 'test_semantic' / 'step_02'
        folder.mkdir(parents=True)
        frame = folder / 'vlm_initial_99.png'
        frame.write_bytes(b'\x89PNG\r\n\x1a\n' + b'fixture')
        def complete(obj):
            message = dict(content=json.dumps(obj))
            return json.dumps(dict(choices=[dict(finish_reason='stop', message=message)])).encode()
        with patch('vlm.deepseek._post') as post, runner.inference_backend(args, self.runs) as (backend, model):
            self.assertEqual(model, 'deepseek-flash')
            post.side_effect = [complete(PALLET), complete(dict(found=True, ambiguous=False, bbox=[1, 2, 100, 200]))]
            unauthorized = InferenceClient(backend.endpoint, token='wrong-session')
            with self.assertRaises(RuntimeError):
                unauthorized.infer({'prompt': 'invalid'}, 3)
            post.assert_not_called()
            agent = NavigationAgent(lambda payload, stage: backend.infer(payload, 3))
            self.assertEqual(agent.plan(args.instruction), [PALLET])
            self.assertTrue(agent.ground('空木托盘', frame, 640, 480, phase='verification')['found'])
            sent = post.call_args.args[0]
            self.assertIn(b'data:image/png;base64,', sent)
            self.assertNotIn(str(folder).encode(), sent)
            self.assertNotIn(b'offline-fake-key', sent)
            self.assertEqual(post.call_count, 2)

    def test_plan_only_never_launches_sim_or_qwen_for_cloud(self):
        args = runner.parse_args(self.argv + ['--vlm-backend', 'deepseek', '--plan-only'])
        with patch('vlm.deepseek.DeepSeekClient.infer', return_value={'text': json.dumps(PALLET)}), \
             patch.object(runner.subprocess, 'Popen') as start, redirect_stdout(StringIO()) as output:
            self.assertEqual(runner.launch(args), 0)
            start.assert_not_called()
        self.assertNotIn('offline-fake-key', output.getvalue())
        self.assertFalse(list(self.runs.iterdir()))

    def test_image_check_selects_one_file_and_never_launches_sim(self):
        from PIL import Image
        path = self.runs / 'view.png'
        Image.new('RGB', (640, 480)).save(path)
        argv = self.argv + ['--vlm-backend', 'deepseek', '--check-image', str(path)]
        args = runner.parse_args(argv)
        def answer(content):
            return json.dumps({'choices': [{'finish_reason': 'stop', 'message': {
                'content': json.dumps(content)}}]}).encode()
        for found in (True, False):
            with patch('vlm.deepseek._post') as post, patch.object(runner.subprocess, 'Popen') as start, \
                 redirect_stdout(StringIO()) as output:
                post.side_effect = [answer(PALLET), answer(dict(found=found, ambiguous=False,
                                                                 bbox=[0, 0, 500, 500] if found else None))]
                self.assertEqual(runner.launch(args), 0 if found else 1)
                start.assert_not_called()
                self.assertEqual(post.call_count, 2)
                result = json.loads(output.getvalue().splitlines()[-1])
                self.assertEqual(result['grounding']['bbox_xyxy_pixels'], [0, 0, 320, 240] if found else None)
        outside = runner.ROOT / 'outside.png'
        outside.write_bytes(path.read_bytes())
        for invalid in (argv[:-1] + [str(outside)], argv + ['--multi-step'], argv + ['--plan-only']):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                runner.parse_args(invalid)

    def test_nav_child_has_only_temporary_local_token(self):
        args = runner.parse_args(self.argv + ['--vlm-backend', 'deepseek', '--controller', 'rpp',
                                             '--multi-step', '--active-search'])
        path = self.runs / 'test.json'
        with patch.object(runner.subprocess, 'Popen') as start, redirect_stdout(StringIO()):
            start.return_value.wait.side_effect = lambda timeout: path.write_text('{"ok":true}')
            start.return_value.returncode = 0
            self.assertEqual(runner.launch(args), 0)
            start.assert_called_once()
            cmd = start.call_args.args[0]
            self.assertIn('--multi-step', cmd)
            self.assertIn('--active-search', cmd)
            self.assertNotIn('offline-fake-key', str(cmd))
            env = start.call_args.kwargs['env']
            self.assertNotIn('DEEPSEEK_API_KEY', env)
            self.assertNotIn('VLM_API_KEY', env)
            self.assertNotEqual(env['VLN_GATEWAY_TOKEN'], 'offline-fake-key')
            with self.assertRaises(FileExistsError):
                runner.launch(args)

    def test_qwen_launch_drops_cloud_key(self):
        args = runner.parse_args(self.argv + ['--vlm-backend', 'qwen'])
        with patch.object(runner, 'wait_for', return_value=dict(ready=True, model='Qwen3-VL-4B-Instruct')), \
             patch.object(runner.subprocess, 'Popen') as start, patch.object(runner.socket, 'socket'):
            with runner.inference_backend(args, self.runs) as (backend, _):
                self.assertIsNone(backend.token)
                self.assertNotIn('VLM_API_KEY', start.call_args.kwargs['env'])
                self.assertNotIn('OPENAI_API_KEY', start.call_args.kwargs['env'])
                self.assertNotIn('DEEPSEEK_API_KEY', start.call_args.kwargs['env'])
                self.assertNotIn('VLM_API_KEY', start.call_args.kwargs['env'])


class MissionTests(unittest.TestCase):
    def setUp(self):
        self.mission = Mission([PALLET, BOX], {})
        self.navigation = dict(task_id='n1', state='SUCCEEDED')
        self.task = self.make_task('1')

    @staticmethod
    def make_task(index):
        data = dict(task_id='s' + index, state='SUCCEEDED', navigation_task_id='n' + index,
                    verification_checks=[dict(rendering_frame=i, ok=True) for i in range(3)])
        return SimpleNamespace(data=data, config={'approach': {'standoff_m': .65}})

    def test_sequential_targets_use_independent_settings(self):
        self.mission.begin(self.task)
        self.assertEqual(self.task.config['approach']['standoff_m'], .85)
        self.assertTrue(self.mission.finish(self.task, self.navigation, {'passed': True}, []))
        task2 = self.make_task('2')
        self.mission.begin(task2)
        self.assertEqual(task2.config, {'approach': {'standoff_m': .65}})
        self.assertTrue(self.mission.finish(task2, dict(self.navigation, task_id='n2'), {'passed': True}, []))
        self.assertEqual(self.mission.data['completed_steps'], 2)
        self.assertEqual(self.mission.data['state'], 'SUCCEEDED')

    def test_stale_feedback_stop_failure_or_reused_observation_halts_chain(self):
        for fault in ('stale', 'stop', 'frame', 'failed', 'missing_id'):
            with self.subTest(fault=fault):
                mission = Mission([PALLET, BOX], {})
                task = self.make_task('1')
                mission.begin(task)
                if fault == 'frame':
                    task.data['verification_checks'][0]['rendering_frame'] = 1
                if fault == 'stale':
                    task.data['navigation_task_id'] = 'different'
                if fault == 'failed':
                    task.data['verification_checks'][0]['ok'] = False
                nav = self.navigation.copy()
                if fault == 'missing_id':
                    task.data['navigation_task_id'] = nav['task_id'] = None
                self.assertFalse(mission.finish(task, nav, {'passed': fault != 'stop'}, []))
                self.assertEqual(mission.data['reason'], 'STEP_EVIDENCE_MISMATCH')
                with self.assertRaises(RuntimeError):
                    mission.begin(self.make_task('2'))
                self.assertEqual(mission.data['steps'][1]['state'], 'PENDING')

    def test_abort_preserves_earlier_result(self):
        self.mission.begin(self.task)
        self.mission.finish(self.task, self.navigation, {'passed': True}, [])
        self.mission.begin(self.make_task('2'))
        Mission.abort(self.mission.data, 'VLM_REQUEST_FAILED')
        self.assertEqual(self.mission.data['completed_steps'], 1)
        self.assertEqual([s['state'] for s in self.mission.data['steps']], ['SUCCEEDED', 'FAILED'])
