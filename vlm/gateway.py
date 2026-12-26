"""在启动器内转发云端推理，Isaac、ROS 和录制进程均不接收 API Key。"""
from contextlib import contextmanager, suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import secrets
import threading

from vlm.chat import ChatError


@contextmanager
def cloud_gateway(client, timeout):
    """每轮独立的回环端口与临时令牌。只提供导航使用的单帧 /infer。"""
    token = secrets.token_urlsafe(32)
    busy = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass  # 不记录请求、图像和鉴权信息

        def reply(self, status, data):
            body = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
            # 仿真取消或调用方先超时时，回环连接可能已经关闭。
            with suppress(ConnectionError, TimeoutError):
                self.send_response(status)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        def do_POST(self):
            if self.path != '/infer':
                return self.reply(404, {})
            if not secrets.compare_digest(self.headers.get('Authorization', '').encode(),
                                          ('Bearer ' + token).encode()):
                return self.reply(403, {})
            if not busy.acquire(blocking=False):
                return self.reply(409, {})
            try:
                size = int(self.headers.get('Content-Length', 0))
                if not 0 < size <= 65536:
                    return self.reply(400, {})
                payload = json.loads(self.rfile.read(size))
                self.reply(200, client.infer(payload, timeout))
            except ChatError as exc:
                self.reply(502, {'error': str(exc)})
            except (ValueError, TypeError):
                self.reply(400, {'error': '无效推理请求'})
            except (ConnectionError, TimeoutError):
                pass
            finally:
                busy.release()

    with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.1,), daemon=True)
        thread.start()
        try:
            yield f'http://127.0.0.1:{server.server_port}', token
        finally:
            server.shutdown()
            thread.join()
