"""仅模拟回环 HTTP 连接，无需模型、API Key 或外部网络。"""
import json
import unittest
from unittest.mock import patch

from vlm.client import InferenceClient, request


class LocalTransportTests(unittest.TestCase):
    def setUp(self):
        mock_connection = patch('vlm.client.HTTPConnection')
        self.addCleanup(mock_connection.stop)
        self.transport = mock_connection.start()
        self.connection = self.transport.return_value
        self.response = self.connection.getresponse.return_value
        self.response.status = 200
        self.endpoint = 'http://localhost:8008'
        self.payload = {'prompt': '目标识别', 'image_path': 'frame.png'}

    @patch.dict('os.environ', {'http_proxy': 'http://proxy.invalid', 'no_proxy': ''})
    def test_local_calls_bypass_proxy_and_send_token_only_to_gateway(self):
        self.response.read.return_value = b'{"ready":true}'
        self.assertTrue(request(self.endpoint, '/health', timeout=1)['ready'])
        self.transport.assert_called_once_with('127.0.0.1', 8008, timeout=1)
        self.assertEqual(self.connection.request.call_args.args[:3], ('GET', '/health', None))
        self.response.read.return_value = b'{"text":"test"}'
        for token in [None, 'session-token']:
            client = InferenceClient(self.endpoint, token=token)
            self.assertEqual(client.infer(self.payload, 10), {'text': 'test'})
            self.transport.assert_called_with('127.0.0.1', 8008, timeout=10.5 if token else 10)
            method, path, body, headers = self.connection.request.call_args.args
            self.assertEqual((method, path), ('POST', '/infer'))
            self.assertEqual(json.loads(body), self.payload)
            if token:
                self.assertEqual(headers['Authorization'], 'Bearer ' + token)
            else:
                self.assertNotIn('Authorization', headers)
        self.assertEqual(request('http://127.0.0.1', '/infer', self.payload), {'text': 'test'})
        self.transport.assert_called_with('127.0.0.1', 80, timeout=90)
        self.assertEqual(self.connection.close.call_count, 4)

    def test_reject_non_local_endpoints_and_paths_before_connecting(self):
        for endpoint in ['http://external.invalid', 'https://localhost', 'http://localhost:0',
                         'http://localhost:65536', 'http://127.0.0.1:8000/path',
                         'http://user:password@localhost', 'http://localhost?x=1',
                         'http://localhost#x', 'http://localhost.invalid', 'http://127.0.0.1\n']:
            with self.subTest(endpoint=endpoint):
                for token in [None, 'session-token']:
                    with self.assertRaises(ValueError):
                        InferenceClient(endpoint, token=token)
                with self.assertRaises(ValueError):
                    request(endpoint, '/health')
        with self.assertRaises(ValueError):
            request(self.endpoint, 'http://external.invalid', self.payload)
        self.transport.assert_not_called()

    def test_health_not_ready_is_retryable_by_wait_for(self):
        for status, body in [(503, b''), (200, b'{"ready":false}'), (200, b'bad json')]:
            self.response.status = status
            self.response.read.return_value = body
            with self.subTest(status=status, body=body), self.assertRaises((OSError, ValueError)):
                request(self.endpoint, '/health')

    def test_redirect_is_not_followed(self):
        self.response.status = 307
        self.response.getheader.return_value = 'https://external.invalid'
        with self.assertRaisesRegex(RuntimeError, '307'):
            InferenceClient(self.endpoint, token='session-token').infer(self.payload, 2)
        self.connection.request.assert_called_once()
        self.connection.close.assert_called_once()
        self.response.read.assert_not_called()

    def test_only_gateway_can_return_known_cloud_messages(self):
        self.response.status = 502
        client = InferenceClient(self.endpoint, token='session-token')
        for error in ['DeepSeek HTTP 401', 'DeepSeek 域名解析失败', 'DeepSeek 输出已截断',
                      'OpenAI-compatible API HTTP 403',
                      'OpenAI-compatible API 响应格式或 JSON 内容无效']:
            self.response.read.return_value = json.dumps({'error': error}).encode()
            with self.assertRaisesRegex(RuntimeError, error):
                client.infer(self.payload, 10)
            with self.assertRaisesRegex(RuntimeError, 'HTTP 502'):
                request(self.endpoint, '/infer', self.payload)
        self.response.read.return_value = b'{"error":"DeepSeek HTTP 401 session-token"}'
        with self.assertRaises(RuntimeError) as ctx:
            client.infer(self.payload, 10)
        self.assertNotIn('session-token', str(ctx.exception))

    def test_network_failure_does_not_echo_raw_request(self):
        self.connection.request.side_effect = TimeoutError('session-token')
        with self.assertRaises(TimeoutError) as ctx:
            InferenceClient(self.endpoint, token='session-token').infer(self.payload, 1)
        self.assertNotIn('session-token', str(ctx.exception))
        self.connection.close.assert_called_once()


if __name__ == '__main__':
    unittest.main()
