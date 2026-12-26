"""标准库本地 VLM 客户端与拒绝无效坐标的输出校验。"""
from contextlib import closing
from http.client import HTTPConnection, HTTPException
import json
import math
import re


_MAX_RESPONSE_BYTES = 1024 * 1024


def _local_port(endpoint):
    match = (re.fullmatch(r'http://(?:127\.0\.0\.1|localhost)(?::([0-9]{1,5}))?/?', endpoint)
             if isinstance(endpoint, str) else None)
    port = int(match[1] or 80) if match else 0
    if not 1 <= port <= 65535:
        raise ValueError('推理服务须使用 http://127.0.0.1 或 http://localhost 和有效端口')
    return port


def _gateway_error(raw):
    """只透传固定诊断。响应原文可能包含凭据或请求内容。"""
    try:
        error = json.loads(raw).get('error')
    except (ValueError, AttributeError, RecursionError):
        error = None
    if not isinstance(error, str):
        return '云端推理转发失败 HTTP 502'
    prefixes = ('DeepSeek', 'OpenAI-compatible API')
    prefix = next((value for value in prefixes if error.startswith(value + ' ')), None)
    reason = error[len(prefix) + 1:] if prefix else ''
    if prefix and (re.fullmatch('HTTP [1-5][0-9]{2}', reason) or reason in {
        '请求超时', '网络请求失败', '域名解析失败', '响应过长',
        '输出已截断', '未正常结束生成', '返回空内容',
        '响应存在重复字段', '响应含非有限值', '响应格式或 JSON 内容无效',
    }):
        return error
    if error in {
        '只支持本地 PNG/JPEG 图像', '图像路径无效', '图像必须在指定目录内',
        '无法读取指定目录内的图像', '图像超过 32 MiB', '图像格式必须为 PNG 或 JPEG',
    }:
        return error
    return '云端推理转发失败 HTTP 502'


def _local_request(port, path, payload, timeout, token=None):
    method = 'GET' if payload is None else 'POST'
    if (method, path) not in (('GET', '/health'), ('POST', '/infer')):
        raise ValueError('只支持 GET /health 和 POST /infer')
    headers = {'Content-Type': 'application/json'}
    if token:
        headers['Authorization'] = 'Bearer ' + token
    try:
        body = None if payload is None else json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()
        # 固定使用 IPv4 回环地址，不解析代理、主机名或重定向目标。
        with closing(HTTPConnection('127.0.0.1', port, timeout=timeout)) as conn:
            conn.request(method, path, body, headers)
            response = conn.getresponse()
            status = response.status
            raw = response.read(_MAX_RESPONSE_BYTES + 1) if status == 200 or (status == 502 and token) else b''
    except TimeoutError:
        raise TimeoutError('本地推理服务请求超时') from None
    except (OSError, HTTPException, ValueError, TypeError, OverflowError, RecursionError):
        raise OSError('本地推理服务请求失败') from None
    if len(raw) > _MAX_RESPONSE_BYTES:
        raise ValueError('本地推理响应过长')
    if status == 502 and token:
        raise RuntimeError(_gateway_error(raw))
    if status != 200:
        if path == '/health':
            raise OSError(f'本地推理服务未就绪 HTTP {status}')
        raise RuntimeError(f'本地推理请求失败 HTTP {status}')
    try:
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError
    except (ValueError, RecursionError):
        raise ValueError('本地推理响应无效') from None
    if path == '/health' and data.get('ready') is not True:
        raise OSError('本地推理服务未就绪')
    return data


def request(endpoint, path, payload=None, timeout=90):
    return _local_request(_local_port(endpoint), path, payload, timeout)


def parse_grounding(text, width, height):
    raw = text.strip()
    if raw.startswith('```') and raw.endswith('```'):
        if '\n' not in raw:
            raise ValueError('无效 JSON 代码块')
        raw = raw.split('\n', 1)[1].rsplit('```', 1)[0].strip()
    data = json.loads(raw)
    if not isinstance(data, dict) or type(data.get('found')) is not bool:
        raise ValueError('必须返回布尔 found')
    ambiguous = data.get('ambiguous', False)
    if type(ambiguous) is not bool or (ambiguous and data['found']):
        raise ValueError('目标唯一性字段矛盾或无效')
    if not data['found']:
        if data.get('bbox') not in (None, []):
            raise ValueError('目标缺失时不能返回坐标')
        return {'found': False, 'ambiguous': ambiguous, 'bbox_xyxy_pixels': None}
    bbox = data.get('bbox')
    if (not isinstance(bbox, list) or len(bbox) != 4 or
            any(type(v) not in (float, int) or not math.isfinite(v) or not 0 <= v <= 1000 for v in bbox)):
        raise ValueError('bbox 必须是 0..1000 的有限数值 xyxy')
    x1, y1, x2, y2 = bbox
    if x2 <= x1 or y2 <= y1:
        raise ValueError('bbox 必须具有正面积')
    return {'found': True, 'bbox_xyxy_1000': bbox,
            'bbox_xyxy_pixels': [x1 * width / 1000, y1 * height / 1000,
                                 x2 * width / 1000, y2 * height / 1000]}


class InferenceClient:
    """统一调用本地服务或云端转发器。回环请求不经过系统代理。"""

    def __init__(self, endpoint, *, token=None):
        if token is not None and (not isinstance(token, str) or not token or not token.isascii()
                                  or not token.isprintable() or ' ' in token):
            raise ValueError('无效的转发令牌')
        self.port = _local_port(endpoint)
        self.endpoint = endpoint
        self.token = token

    def infer(self, payload, timeout):
        # 云端请求由转发器按原超时执行，留半秒让回环连接接收其错误信息。
        return _local_request(self.port, '/infer', payload, timeout + 0.5 if self.token else timeout, self.token)
