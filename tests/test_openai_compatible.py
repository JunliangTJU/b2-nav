"""Tests for the provider-neutral OpenAI-compatible VLM backend."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from vlm.chat import ChatError
from vlm.openai_compatible import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    OpenAICompatibleClient,
    _endpoint,
    get_api_key,
)


class OpenAICompatibleTests(unittest.TestCase):
    def test_endpoint_normalization(self):
        self.assertEqual(
            _endpoint(DEFAULT_BASE_URL),
            ('https', 'api.openai.com', None, '/v1/chat/completions'),
        )
        self.assertEqual(
            _endpoint('http://localhost:8000/v1'),
            ('http', 'localhost', 8000, '/v1/chat/completions'),
        )
        self.assertEqual(
            _endpoint('https://provider.example/v1/chat/completions'),
            ('https', 'provider.example', None, '/v1/chat/completions'),
        )

    def test_endpoint_rejects_credentials_query_and_wrong_scheme(self):
        for value in [
            'ftp://provider.example/v1',
            'https://user:pass@provider.example/v1',
            'https://provider.example/v1?key=secret',
            'https://provider.example/v1#fragment',
        ]:
            with self.subTest(value=value), self.assertRaises(ChatError):
                _endpoint(value)

    def test_api_key_precedence(self):
        with patch.dict(os.environ, {'OPENAI_API_KEY': 'openai-key'}, clear=True):
            self.assertEqual(get_api_key(), 'openai-key')
        with patch.dict(os.environ, {
            'VLM_API_KEY': 'generic-key', 'OPENAI_API_KEY': 'openai-key'}, clear=True):
            self.assertEqual(get_api_key(), 'generic-key')
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(get_api_key(), '')

    def test_chat_completion_uses_configured_provider(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            client = OpenAICompatibleClient(
                'test-secret', 'test-model', image_root=root,
                base_url='https://provider.example/v1',
            )
            payload = {
                'model': 'test-model',
                'choices': [{
                    'finish_reason': 'stop',
                    'message': {'role': 'assistant', 'content': '{"steps": []}'},
                }],
                'usage': {'prompt_tokens': 3, 'completion_tokens': 2},
            }
            with patch('vlm.openai_compatible.HTTPSConnection') as transport:
                response = transport.return_value.getresponse.return_value
                response.status = 200
                response.read.return_value = json.dumps(payload).encode()
                answer = client.infer({'prompt': 'test'}, timeout=5)

            transport.assert_called_once_with('provider.example', timeout=5)
            call = transport.return_value.request.call_args
            self.assertEqual(call.args, ('POST', '/v1/chat/completions'))
            self.assertEqual(call.kwargs['headers']['Authorization'], 'Bearer test-secret')
            self.assertNotIn(b'test-secret', call.kwargs['body'])
            self.assertEqual(json.loads(call.kwargs['body'])['model'], 'test-model')
            self.assertEqual(answer['backend'], 'api')
            self.assertEqual(answer['requested_model'], 'test-model')
            self.assertEqual(answer['model'], 'test-model')

    def test_client_rejects_invalid_endpoint_before_connecting(self):
        with TemporaryDirectory() as directory:
            with self.assertRaises(ChatError):
                OpenAICompatibleClient(
                    'test-secret', DEFAULT_MODEL, image_root=Path(directory),
                    base_url='mailto:provider.example',
                )


if __name__ == '__main__':
    unittest.main()
