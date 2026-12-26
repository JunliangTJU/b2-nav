"""云端 Chat Completions 的公共协议、图像范围检查和安全错误处理。"""
import base64
from contextlib import closing
from http.client import HTTPException
import json
import math
from pathlib import Path
import socket
import time


_MAX_IMAGE_BYTES = 32 * 1024 * 1024
_MAX_RESPONSE_BYTES = 1024 * 1024


class ChatError(RuntimeError):
    """可写入导航日志的错误，不携带凭据、图像或服务端原始消息。"""


def _inline_image(image_path, root):
    if not isinstance(image_path, (str, Path)) or '://' in str(image_path):
        raise ChatError('只支持本地 PNG/JPEG 图像')
    try:
        path = Path(image_path).resolve(strict=True)
    except (OSError, ValueError, RuntimeError):
        raise ChatError('图像路径无效') from None
    try:
        if not path.is_relative_to(root) or not path.is_file():
            raise ChatError('图像必须在指定目录内')
        with path.open('rb') as src:
            data = src.read(_MAX_IMAGE_BYTES + 1)
    except OSError:
        raise ChatError('无法读取指定目录内的图像') from None
    if len(data) > _MAX_IMAGE_BYTES:
        raise ChatError('图像超过 32 MiB')
    if data.startswith(b'\x89PNG\r\n\x1a\n'):
        mime = 'image/png'
    elif data.startswith(b'\xff\xd8\xff'):
        mime = 'image/jpeg'
    else:
        raise ChatError('图像格式必须为 PNG 或 JPEG')
    return f'data:{mime};base64,' + base64.b64encode(data).decode('ascii')


def post_chat(connection_factory, host, path, body, api_key, timeout):
    # 直连后端指定的 HTTPS 主机，不跟随重定向，不自动重试计费请求。
    try:
        with closing(connection_factory(host, timeout=timeout)) as connection:
            connection.request('POST', path, body=body, headers={
                'Authorization': 'Bearer ' + api_key,
                'Content-Type': 'application/json',
            })
            response = connection.getresponse()
            if response.status != 200:
                raise ChatError(f'HTTP {response.status}')
            raw = response.read(_MAX_RESPONSE_BYTES + 1)
    except TimeoutError:
        raise ChatError('请求超时') from None
    except socket.gaierror:
        raise ChatError('域名解析失败') from None
    except (OSError, HTTPException, ValueError, OverflowError):
        raise ChatError('网络请求失败') from None
    if len(raw) > _MAX_RESPONSE_BYTES:
        raise ChatError('响应过长')
    return raw


def _unique_fields(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ChatError('响应存在重复字段')
    return obj


def _reject_constant(_):
    # 标准库默认也接受 JSON 规范之外的 NaN 和 Infinity。
    raise ChatError('响应含非有限值')


def _decode(raw, requested_model, *, require_json=True):
    try:
        result = json.loads(raw, object_pairs_hook=_unique_fields, parse_constant=_reject_constant)
        model = result.get('model', requested_model)
        if not isinstance(model, str) or not model.strip() or 'error' in result:
            raise ValueError
        choices = result['choices']
        if not isinstance(choices, list) or len(choices) != 1:
            raise ValueError
        choice = choices[0]
        if choice['finish_reason'] == 'length':
            raise ChatError('输出已截断')
        if choice['finish_reason'] != 'stop':
            raise ChatError('未正常结束生成')
        message = choice['message']
        text = message['content']
        if (message.get('role', 'assistant') != 'assistant' or message.get('tool_calls')
                or message.get('refusal') or not isinstance(text, str)):
            raise ValueError
        # JSON 模式下即使 finish_reason=stop，仍可能收到全空格。
        if not text.strip():
            raise ChatError('返回空内容')
        if require_json:
            obj = json.loads(text, object_pairs_hook=_unique_fields, parse_constant=_reject_constant)
            if not isinstance(obj, dict):
                raise ValueError
        usage = result.get('usage', {})
        counts = [usage.get(name) for name in ('prompt_tokens', 'completion_tokens')]
        if any(n is not None and (type(n) is not int or n < 0) for n in counts):
            raise ValueError
    except (KeyError, TypeError, AttributeError, ValueError, RecursionError):
        raise ChatError('响应格式或 JSON 内容无效') from None
    return {'text': text, 'input_tokens': counts[0], 'output_tokens': counts[1],
            'model': model, 'requested_model': requested_model}


class ChatClient:
    """只向云端发送导航提示词和可选的单帧 RGB 图像。"""

    backend: str
    label: str
    key_name: str
    image_options: dict
    request_options: dict

    def __init__(self, api_key, model, *, image_root):
        if (not isinstance(api_key, str) or not api_key or not api_key.isascii()
                or not api_key.isprintable() or ' ' in api_key):
            raise ChatError(f'缺少有效的 {self.key_name}')
        if not isinstance(model, str) or not model.strip():
            raise ChatError(f'缺少 {self.label} 模型名')
        self._api_key = api_key
        self.model = model
        self._image_root = Path(image_root).resolve()

    def _send(self, body, timeout):
        raise NotImplementedError

    def infer(self, payload: dict, timeout: float) -> dict:
        return self._complete(payload, timeout, require_json=True)

    def _complete(self, payload, timeout, *, require_json):
        if type(timeout) not in (float, int) or not math.isfinite(timeout) or timeout <= 0:
            raise ChatError('无效的请求超时')
        if not isinstance(payload, dict):
            raise ChatError('无效的推理请求')
        prompt = payload.get('prompt')
        tokens = payload.get('max_new_tokens', 192)
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 8000:
            raise ChatError('提示词为空或过长')
        if type(tokens) is not int or not 1 <= tokens <= 512:
            raise ChatError('无效的 max_new_tokens')

        content = prompt
        if payload.get('image_path') is not None:
            url = _inline_image(payload['image_path'], self._image_root)
            content = [
                {'type': 'image_url', 'image_url': {'url': url, **self.image_options}},
                {'type': 'text', 'text': prompt},
            ]
        body = json.dumps({
            'model': self.model,
            'messages': [{'role': 'user', 'content': content}],
            'stream': False,
            'max_tokens': tokens,
            **self.request_options,
        }).encode('utf-8')
        start = time.perf_counter()
        try:
            raw = self._send(body, timeout)
            elapsed = time.perf_counter() - start
            answer = _decode(raw, self.model, require_json=require_json)
        except ChatError as exc:
            raise ChatError(f'{self.label} {exc}') from None
        return dict(answer, backend=self.backend, generation_seconds=elapsed)
