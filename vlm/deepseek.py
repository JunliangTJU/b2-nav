"""DeepSeek-compatible vision-language backend."""
from http.client import HTTPSConnection

from vlm.chat import ChatClient, ChatError as DeepSeekError, post_chat

DEFAULT_MODEL = 'deepseek-flash'


def _post(body, api_key, timeout):
    return post_chat(HTTPSConnection, 'api.deepseek.com', '/chat/completions',
                     body, api_key, timeout)


class DeepSeekClient(ChatClient):
    backend = 'deepseek'
    label = 'DeepSeek'
    key_name = 'DEEPSEEK_API_KEY'
    image_options = {'detail': 'original'}
    request_options = {'thinking': {'type': 'disabled'},
                       'response_format': {'type': 'json_object'}, 'temperature': 0}

    def __init__(self, api_key, model=DEFAULT_MODEL, *, image_root):
        super().__init__(api_key, model, image_root=image_root)

    def _send(self, body, timeout):
        return _post(body, self._api_key, timeout)
