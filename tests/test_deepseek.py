"""只拦截 HTTPS 传输层，测试不读取环境变量或调用外部服务。"""
import base64
from http.client import HTTPException
import json
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import patch

from vlm.client import parse_grounding
from vlm.deepseek import DEFAULT_MODEL, DeepSeekClient, DeepSeekError
from vlm.instructions import INSTRUCTION_PROMPT, grounding_prompt, parse_instruction


def completion(text, finish='stop'):
    return {
        'model': 'deepseek-flash-test',
        'choices': [{'finish_reason': finish, 'message': {
            'role': 'assistant', 'content': text, 'reasoning_content': 'not forwarded',
        }}],
        'usage': {'prompt_tokens': 86, 'completion_tokens': 32},
    }


class DeepSeekTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / 'frames'
        self.root.mkdir()
        self.key = 'offline-test-only'
        self.client = DeepSeekClient(self.key, image_root=self.root)
        transport = patch('vlm.deepseek.HTTPSConnection')
        self.addCleanup(transport.stop)
        self.transport = transport.start()
        self.connection = self.transport.return_value
        self.response = self.connection.getresponse.return_value
        self.response.status = 200
        self.payload = {'prompt': INSTRUCTION_PROMPT + '"去叉车附近停下"', 'max_new_tokens': 128}

    def test_instruction_matches_existing_navigation_contract(self):
        text = json.dumps({'action': 'approach_and_stop', 'target_category': 'forklift',
                           'target_color': None, 'target_description': '叉车'})
        self.response.read.return_value = json.dumps(completion(text)).encode()
        answer = self.client.infer(self.payload, timeout=7.5)
        self.transport.assert_called_once_with('api.deepseek.com', timeout=7.5)
        call = self.connection.request.call_args
        self.assertEqual(call.args, ('POST', '/chat/completions'))
        self.assertEqual(call.kwargs['headers']['Authorization'], 'Bearer ' + self.key)
        self.assertNotIn(self.key.encode(), call.kwargs['body'])
        body = json.loads(call.kwargs['body'])
        self.assertEqual(body['model'], DEFAULT_MODEL)
        self.assertEqual(body['thinking'], {'type': 'disabled'})
        self.assertEqual(body['response_format'], {'type': 'json_object'})
        self.assertIs(body['stream'], False)
        self.assertEqual(body['max_tokens'], 128)
        self.assertEqual(body['messages'], [{'role': 'user', 'content': self.payload['prompt']}])
        self.assertEqual(parse_instruction(answer['text'])['target_category'], 'forklift')
        self.assertEqual(answer['model'], 'deepseek-flash-test')
        self.assertEqual(answer['requested_model'], 'deepseek-flash')
        self.assertEqual(answer['backend'], 'deepseek')
        self.assertEqual((answer['input_tokens'], answer['output_tokens']), (86, 32))
        self.assertGreaterEqual(answer['generation_seconds'], 0)
        self.assertNotIn('not forwarded', str(answer))
        self.connection.close.assert_called_once()

    def test_grounding_sends_only_inline_image_and_prompt(self):
        text = '{"found":true,"ambiguous":false,"bbox":[100,200,500,600]}'
        result = completion(text)
        del result['model']
        self.response.read.return_value = json.dumps(result).encode()
        for mime, data in [('png', b'\x89PNG\r\n\x1a\nimage'), ('jpeg', b'\xff\xd8\xffimage')]:
            with self.subTest(mime=mime):
                path = self.root / 'frame.png'
                path.write_bytes(data)
                prompt = grounding_prompt('蓝色运输小车')
                answer = self.client.infer({'image_path': str(path), 'prompt': prompt}, 10)
                raw = self.connection.request.call_args.kwargs['body']
                self.assertNotIn(str(path).encode(), raw)
                image, text_block = json.loads(raw)['messages'][0]['content']
                self.assertEqual(image['type'], 'image_url')
                self.assertEqual(image['image_url']['url'],
                                 f'data:image/{mime};base64,' + base64.b64encode(data).decode())
                self.assertEqual(text_block, {'type': 'text', 'text': prompt})
                self.assertEqual(answer['model'], DEFAULT_MODEL)
                box = parse_grounding(answer['text'], 640, 480)
                self.assertEqual(box['bbox_xyxy_pixels'], [64, 96, 320, 288])

    def test_never_upload_other_files_or_external_urls(self):
        outside = self.root.parent / 'outside.png'
        outside.write_bytes(b'\x89PNG\r\n\x1a\nimage')
        link = self.root / 'linked.png'
        link.symlink_to(outside)
        fake = self.root / 'fake.png'
        fake.write_bytes(b'text pretending to be an image')
        for invalid in [outside, link, fake, self.root, self.root / 'missing', 'https://invalid/img.png']:
            with self.subTest(image=invalid), self.assertRaises(DeepSeekError):
                self.client.infer(dict(self.payload, image_path=str(invalid)), 5)
        self.transport.assert_not_called()

    def test_invalid_inputs_fail_before_connecting(self):
        for key in [None, '', '   ', 'key\r\nheader']:
            with self.subTest(key=key), self.assertRaises(DeepSeekError):
                DeepSeekClient(key, image_root=self.root)
        for payload, timeout in [({}, 1), ({'prompt': ' '}, 1),
                                 (dict(self.payload, max_new_tokens=True), 1),
                                 (dict(self.payload, max_new_tokens=513), 1),
                                 (self.payload, 0), (self.payload, float('nan'))]:
            with self.assertRaises(DeepSeekError):
                self.client.infer(payload, timeout)
        self.transport.assert_not_called()

    def test_no_retry_redirect_or_raw_http_errors(self):
        self.response.read.return_value = self.key.encode()
        for status in [302, 307, 401, 429, 503]:
            self.connection.reset_mock()
            self.response.status = status
            with self.subTest(status=status), self.assertRaisesRegex(DeepSeekError, str(status)) as ctx:
                self.client.infer(self.payload, 1)
            self.assertNotIn(self.key, str(ctx.exception))
            self.connection.request.assert_called_once()
            self.response.read.assert_not_called()
            self.connection.close.assert_called_once()

    def test_network_errors_are_sanitized(self):
        for error in [TimeoutError, OSError, HTTPException]:
            self.connection.reset_mock()
            self.connection.request.side_effect = error(self.key + self.payload['prompt'])
            with self.subTest(error=error), self.assertRaises(DeepSeekError) as ctx:
                self.client.infer(self.payload, 1)
            self.assertNotIn(self.key, str(ctx.exception))
            self.assertNotIn(self.payload['prompt'], str(ctx.exception))
            self.connection.request.assert_called_once()
            self.connection.close.assert_called_once()

    def test_dns_failure_is_distinct_from_auth_failure(self):
        self.connection.request.side_effect = socket.gaierror(self.key)
        with self.assertRaisesRegex(DeepSeekError, '^DeepSeek 域名解析失败$'):
            self.client.infer(self.payload, 1)

    def test_reject_incomplete_or_invalid_responses(self):
        bad = [None, {'choices': []}, {'choices': [None]}, {'error': self.key},
               completion('{}', 'length'), completion('{}', 'content_filter'),
               completion('{}', 'tool_calls'), completion(None), completion('  '),
               completion('not json'), completion('[]'), completion('{"found":true,"found":false}'),
               completion('{"found":true,"bbox":[0,10,NaN,400]}')]
        for raw in [b'not json', *(json.dumps(x).encode() for x in bad)]:
            self.response.read.return_value = raw
            with self.subTest(response=raw), self.assertRaises(DeepSeekError) as ctx:
                self.client.infer(self.payload, 1)
            self.assertNotIn(self.key, str(ctx.exception))


if __name__ == '__main__':
    unittest.main()
