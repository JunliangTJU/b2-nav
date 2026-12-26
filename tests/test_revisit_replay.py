"""Check that offline P2 evaluation cannot silently use another prompt or sensor frame."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from scripts.demo.check_revisit import collect


class RevisitReplayTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.out = self.folder / 'probe'
        self.groups = {'initial': [dict(image='0.png')]}
        Image.new('RGB', (64, 48)).save(self.folder / '0.png')
        (self.folder / '0.npz').write_bytes(b'sensor')
        cart = dict(action='approach_and_stop', target_description='蓝色运输小车',
                    target_category='dolly', target_color='blue')
        plan = [dict(cart, relation='beside_forklift'),
                dict(cart, target_description='单独放在地上的紫色料箱', target_category='bin',
                     target_color='purple'), dict(cart, same_instance_as_step=1)]
        with patch('scripts.demo.check_revisit.get_api_key', return_value='test'), \
                patch('scripts.demo.check_revisit.OpenAICompatibleClient') as client, \
                patch('builtins.print'):
            client.return_value.infer.side_effect = [
                dict(text=json.dumps(dict(steps=plan))), dict(text='{"carts":[],"forklifts":[]}')]
            self.expected = collect(self.folder, self.out, self.groups, replay=False)
            self.assertEqual(client.return_value.infer.call_count, 2)

    def replay(self):
        with patch('scripts.demo.check_revisit.get_api_key', side_effect=AssertionError), \
                patch('scripts.demo.check_revisit.OpenAICompatibleClient', side_effect=AssertionError):
            return collect(self.folder, self.out, self.groups, replay=True)

    def test_replay_needs_no_credentials_or_fallback(self):
        self.assertEqual(self.replay(), self.expected)
        (self.out / 'calls/0.json').unlink()
        with self.assertRaises(FileNotFoundError):
            self.replay()

    def test_modified_sensor_payload_or_prompt_rejected(self):
        for ext in ('png', 'npz'):
            path = self.folder / f'0.{ext}'
            content = path.read_bytes()
            path.write_bytes(content + b'changed')
            with self.assertRaises(ValueError):
                self.replay()
            path.write_bytes(content)
        record = self.out / 'calls/instruction.json'
        cache = json.loads(record.read_text())
        cache['request']['prompt'] = 'unrelated'
        record.write_text(json.dumps(cache))
        with self.assertRaises(ValueError):
            self.replay()
