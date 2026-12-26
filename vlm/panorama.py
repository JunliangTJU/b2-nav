"""Optional SSE transport for the local sweep runner. Credentials stay in its gateway."""
from contextlib import closing
from http.client import HTTPConnection, HTTPSConnection, HTTPException
import json
import math
import time

from vlm.chat import ChatError, _MAX_RESPONSE_BYTES, _decode, _inline_image, _unique_fields
from vlm.openai_compatible import OpenAICompatibleClient


def read_stream(response, model, start, timeout):
    """Only consume visible answer deltas. Never log internal reasoning or a server error."""
    fragments, times = [], []
    size, stopped, done = 0, False, False
    actual = model
    for raw in response:
        elapsed = time.monotonic()-start
        size += len(raw)
        if elapsed>timeout or size>_MAX_RESPONSE_BYTES:
            raise ChatError('请求超时' if elapsed>timeout else '响应过长')
        raw=raw.strip()
        if not raw or raw.startswith(b':') or raw.startswith(b'event:'):
            continue
        if not raw.startswith(b'data:'):
            raise ChatError('响应格式或 JSON 内容无效')
        data=raw[5:].strip()
        if data==b'[DONE]':
            done=True
            break
        chunk=json.loads(data,object_pairs_hook=_unique_fields)
        if 'error' in chunk:
            raise ChatError('未正常结束生成')
        actual=chunk.get('model',actual)
        choices=chunk.get('choices',[])
        if not choices:
            continue
        if len(choices)!=1 or stopped:
            raise ChatError('未正常结束生成')
        choice=choices[0]
        delta=choice.get('delta') or {}
        if (delta.get('role','assistant')!='assistant' or delta.get('refusal')
                or delta.get('tool_calls') or choice.get('index',0)!=0):
            raise ChatError('响应格式或 JSON 内容无效')
        text=delta.get('content')
        if text:
            if not isinstance(text,str):
                raise ChatError('响应格式或 JSON 内容无效')
            fragments.append(text)
            times.append(round(elapsed,6))
        if choice.get('finish_reason') is not None:
            if choice['finish_reason']!='stop':
                raise ChatError('未正常结束生成')
            stopped=True
    if not (done and stopped and fragments):
        raise ChatError('未正常结束生成')
    packet=dict(model=actual,choices=[dict(finish_reason='stop',message={'content':''.join(fragments)})])
    answer=_decode(json.dumps(packet),model)
    return dict(answer,transport='sse',first_content_s=times[0],chunks=len(times),
                chunk_times_s=times,chunk_chars=[len(f) for f in fragments])


class PanoramaClient(OpenAICompatibleClient):
    def infer(self,payload,timeout):
        if not isinstance(payload,dict) or not payload.get('panorama_stream'):
            return super().infer(payload,timeout)
        prompt=payload.get('prompt')
        tokens=payload.get('max_new_tokens',192)
        if (not isinstance(prompt,str) or not 0<len(prompt.strip())<=8000 or type(tokens)!=int
                or not 1<=tokens<=512 or not math.isfinite(timeout) or timeout<=0):
            raise ChatError('无效的推理请求')
        url=_inline_image(payload.get('image_path'),self._image_root)
        content=[dict(type='image_url',image_url={'url':url}),dict(type='text',text=prompt)]
        body=json.dumps(dict(model=self.model,stream=True,max_tokens=tokens,
                        messages=[dict(role='user',content=content)])).encode()
        start=time.monotonic()
        try:
            factory = HTTPSConnection if self.scheme == 'https' else HTTPConnection
            host = self.host if self.port is None else f'{self.host}:{self.port}'
            with closing(factory(host, timeout=timeout)) as conn:
                conn.request('POST', self.path, body=body, headers={
                    'Authorization':'Bearer '+self._api_key,'Content-Type':'application/json',
                    'Accept':'text/event-stream'})
                r=conn.getresponse()
                if r.status!=200:
                    raise ChatError(f'HTTP {r.status}')
                if 'application/json' in r.getheader('Content-Type','').lower():
                    raw=r.read(_MAX_RESPONSE_BYTES+1)
                    if len(raw)>_MAX_RESPONSE_BYTES:
                        raise ChatError('响应过长')
                    answer=dict(_decode(raw,self.model),transport='json',chunks=1)
                else:
                    answer=read_stream(r,self.model,start,timeout)
        except ChatError as exc:
            raise ChatError(f'{self.label} {exc}') from None
        except (KeyError,TypeError,AttributeError,ValueError,OSError,HTTPException,RecursionError):
            raise ChatError(f'{self.label} 网络请求失败') from None
        return dict(answer,backend=self.backend,generation_seconds=time.monotonic()-start)
