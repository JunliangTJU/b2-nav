"""OpenAI-compatible vision-language backend.

The client accepts any HTTPS endpoint implementing the Chat Completions schema.
Use ``VLM_API_BASE_URL`` and ``VLM_API_KEY`` to connect to OpenAI, a hosted
provider, or a self-hosted vLLM/Ollama gateway without changing navigation code.
"""
from http.client import HTTPConnection, HTTPSConnection
import os
from urllib.parse import urlsplit

from vlm.chat import ChatClient, ChatError, post_chat

DEFAULT_BASE_URL = os.environ.get('VLM_API_BASE_URL', 'https://api.openai.com/v1')
DEFAULT_MODEL = os.environ.get('VLM_API_MODEL', 'gpt-4o-mini')


def get_api_key():
    """Read a generic API key from the environment only.

    ``OPENAI_API_KEY`` is accepted as a compatibility fallback for users who
    already use the OpenAI SDK. The project-specific name is preferred.
    """
    return os.environ.get('VLM_API_KEY', os.environ.get('OPENAI_API_KEY', '')).strip()


def _endpoint(base_url):
    if not isinstance(base_url, str) or not base_url.strip():
        raise ChatError('缺少 VLM_API_BASE_URL')
    parsed = urlsplit(base_url.strip())
    if parsed.scheme not in ('https', 'http') or not parsed.hostname:
        raise ChatError('VLM_API_BASE_URL 必须是 http(s) URL')
    if parsed.query or parsed.fragment or parsed.username or parsed.password:
        raise ChatError('VLM_API_BASE_URL 不应包含查询参数或用户凭据')
    path = parsed.path.rstrip('/')
    if not path.endswith('/chat/completions'):
        path += '/chat/completions'
    if not path.startswith('/'):
        path = '/' + path
    port = parsed.port
    if parsed.scheme == 'https' and port == 443:
        port = None
    if parsed.scheme == 'http' and port == 80:
        port = None
    return parsed.scheme, parsed.hostname, port, path


class OpenAICompatibleClient(ChatClient):
    """Client for providers implementing OpenAI Chat Completions."""

    backend = 'api'
    label = 'OpenAI-compatible API'
    key_name = 'VLM_API_KEY'
    image_options = {}
    request_options = {'temperature': 0}

    def __init__(self, api_key, model=DEFAULT_MODEL, *, image_root,
                 base_url=DEFAULT_BASE_URL):
        super().__init__(api_key, model, image_root=image_root)
        self.scheme, self.host, self.port, self.path = _endpoint(base_url)
        self.base_url = base_url.rstrip('/')

    def _send(self, body, timeout):
        factory = HTTPSConnection if self.scheme == 'https' else HTTPConnection
        host = self.host if self.port is None else f'{self.host}:{self.port}'
        return post_chat(factory, host, self.path, body, self._api_key, timeout)
