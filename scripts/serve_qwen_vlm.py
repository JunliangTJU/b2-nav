#!/usr/bin/env python3
"""使用 .venv-vlm 启动仅监听回环地址的单请求 BF16 图像推理服务。"""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8008)
    parser.add_argument('--model-dir', default=str(ROOT / 'models/Qwen3-VL-4B-Instruct'))
    args = parser.parse_args()
    import torch
    from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
    from qwen_vl_utils import process_vision_info
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    started = time.perf_counter()
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_dir, dtype=torch.bfloat16, device_map={'': 'cuda:0'},
        attn_implementation='sdpa', local_files_only=True).eval()
    processor = AutoProcessor.from_pretrained(args.model_dir, local_files_only=True,
                                              min_pixels=65536, max_pixels=393216)
    health = {'ready': True, 'model': 'Qwen3-VL-4B-Instruct', 'dtype': 'bfloat16',
              'attention_backend': 'sdpa', 'load_seconds': time.perf_counter() - started}
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, value):
            body = json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.reply(200, health) if self.path == '/health' else self.reply(404, {'error': 'not found'})

        def do_POST(self):
            if self.path != '/infer':
                self.reply(404, {'error': 'not found'})
                return
            acquired = False
            try:
                size = int(self.headers.get('Content-Length', 0))
                if not 0 < size <= 65536:
                    raise ValueError('invalid request length')
                data = json.loads(self.rfile.read(size))
                image = Path(data['image_path']).resolve() if data.get('image_path') else None
                if image is not None and (not image.is_file() or not image.is_relative_to(ROOT / 'outputs')):
                    raise ValueError('image_path 必须是工程 outputs 中已存在的图像')
                prompt = data['prompt']
                tokens = data.get('max_new_tokens', 192)
                if not isinstance(prompt, str) or not 0 < len(prompt) <= 8000:
                    raise ValueError('invalid prompt')
                if type(tokens) is not int or not 1 <= tokens <= 512:
                    raise ValueError('invalid max_new_tokens')
                acquired = lock.acquire(blocking=False)
                if not acquired:
                    self.reply(409, {'error': 'single inference request already running'})
                    return
                content = ([{'type': 'image', 'image': str(image)}] if image else [])
                content.append({'type': 'text', 'text': prompt})
                messages = [{'role': 'user', 'content': content}]
                text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                images, videos = process_vision_info(messages)
                inputs = processor(text=[text], images=images, videos=videos, padding=True,
                                   return_tensors='pt').to('cuda:0')
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                begin = time.perf_counter()
                with torch.inference_mode():
                    generated = model.generate(**inputs, max_new_tokens=tokens, do_sample=False)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - begin
                tail = generated[:, inputs.input_ids.shape[1]:]
                result = {'text': processor.batch_decode(tail, skip_special_tokens=True,
                          clean_up_tokenization_spaces=False)[0], 'generation_seconds': elapsed,
                          'input_tokens': int(inputs.input_ids.shape[1]), 'output_tokens': int(tail.shape[1]),
                          'peak_reserved_gib': torch.cuda.max_memory_reserved() / 1024**3}
                self.reply(200, result)
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                self.reply(400, {'error': str(exc)})
            except Exception as exc:
                self.reply(500, {'error': str(exc)})
            finally:
                if acquired:
                    lock.release()

    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    print('VLM_READY', json.dumps(health), flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
