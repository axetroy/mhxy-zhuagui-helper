from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import json
import threading
from urllib.parse import urlparse
import time

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DEBUG_DIR = BASE_DIR / "debug_frames"
LATEST_IMAGE = DEBUG_DIR / "ghost_hunt.jpg"
HOST = "127.0.0.1"
PORT = 8000

_LATEST_IMAGE_BYTES = None
_LATEST_IMAGE_VERSION = 0
_LATEST_IMAGE_UPDATED_AT = None
_LATEST_IMAGE_LOCK = threading.Lock()


def _build_placeholder_image_bytes():
  canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
  canvas[:] = (20, 26, 51)
  cv2.putText(canvas, "Waiting for preview frame...", (80, 320), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
  cv2.putText(canvas, "OCR main.py is running, but no frame has been pushed yet.", (80, 370), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (180, 190, 230), 2, cv2.LINE_AA)
  cv2.putText(canvas, "The page will auto-refresh once a frame arrives.", (80, 420), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (180, 190, 230), 2, cv2.LINE_AA)
  success, buffer = cv2.imencode(".jpg", canvas)
  return buffer.tobytes() if success else b""


_PLACEHOLDER_IMAGE_BYTES = _build_placeholder_image_bytes()

INDEX_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>OCR 结果预览</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #0b1020;
      --panel: #121a33;
      --border: #263155;
      --text: #e7ecff;
      --muted: #8b97c7;
      --accent: #ffb347;
    }
    html, body {
      margin: 0;
      width: 100%;
      height: 100%;
      overflow: hidden;
      background: radial-gradient(circle at top, #18254a 0%, var(--bg) 55%);
      color: var(--text);
      font-family: "Segoe UI", "Microsoft YaHei", sans-serif;
    }
    .wrap {
      width: 100%;
      height: 100dvh;
      display: flex;
      align-items: stretch;
      padding: 8px;
      box-sizing: border-box;
    }
    .card {
      flex: 1;
      display: flex;
      flex-direction: column;
      min-width: 0;
      background: rgba(18, 26, 51, 0.92);
      border: 1px solid var(--border);
      border-radius: 12px;
      box-shadow: 0 20px 60px rgba(0, 0, 0, 0.35);
      overflow: hidden;
    }
    .header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      padding: 10px 14px;
      border-bottom: 1px solid var(--border);
    }
    .title {
      font-size: 16px;
      font-weight: 700;
      letter-spacing: 0.3px;
    }
    .meta {
      font-size: 12px;
      color: var(--muted);
      white-space: nowrap;
    }
    .body {
      flex: 1;
      display: flex;
      flex-direction: column;
      padding: 8px;
      min-height: 0;
    }
    .frame-wrap {
      flex: 1;
      position: relative;
      display: flex;
      align-items: center;
      justify-content: center;
      min-height: 0;
      overflow: hidden;
    }
    .frame {
      width: 100%;
      height: 100%;
      max-width: 100%;
      max-height: 100%;
      display: block;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: #0b1020;
      object-fit: contain;
    }
    .hint {
      position: absolute;
      left: 10px;
      bottom: 10px;
      padding: 6px 10px;
      font-size: 11px;
      color: #dce3ff;
      background: rgba(7, 12, 28, 0.62);
      border: 1px solid rgba(120, 139, 201, 0.35);
      border-radius: 999px;
      backdrop-filter: blur(6px);
    }
    .dot {
      display: inline-block;
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: var(--accent);
      box-shadow: 0 0 12px var(--accent);
      margin-right: 8px;
      vertical-align: middle;
    }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="card">
      <div class="header">
        <div>
          <div class="title">OCR 结果预览</div>
          <div class="meta"><span class="dot"></span>自动刷新最新图片</div>
        </div>
        <div class="meta" id="status">等待图片...</div>
      </div>
      <div class="body">
        <div class="frame-wrap">
          <img id="frame" class="frame" alt="latest frame" />
          <div class="hint">自动刷新最新图片（1 秒）</div>
        </div>
      </div>
    </div>
  </div>

  <script>
    const statusEl = document.getElementById('status');
    const frameEl = document.getElementById('frame');
    let lastVersion = null;

    async function refreshFrame() {
      try {
        const stateResp = await fetch('/state?t=' + Date.now(), { cache: 'no-store' });
        if (!stateResp.ok) {
          statusEl.textContent = '状态接口不可用';
          return;
        }

        const state = await stateResp.json();
        const version = state.version ?? 0;

        if (version === lastVersion) {
          statusEl.textContent = state.has_frame ? ('已更新：' + new Date((state.updated_at || Date.now())).toLocaleTimeString()) : '等待图片...';
          return;
        }

        lastVersion = version;

        const resp = await fetch('/image?v=' + version + '&t=' + Date.now(), { cache: 'no-store' });
        if (!resp.ok) {
          statusEl.textContent = '图片不存在或尚未生成';
          frameEl.removeAttribute('src');
          return;
        }

        frameEl.src = '/image?v=' + version + '&t=' + Date.now();
        statusEl.textContent = state.has_frame ? ('已更新：' + new Date((state.updated_at || Date.now())).toLocaleTimeString()) : '等待图片...';
      } catch (err) {
        statusEl.textContent = '读取失败：' + err;
      }
    }

    refreshFrame();
    setInterval(refreshFrame, 1000);
  </script>
</body>
</html>
"""


class PreviewHandler(BaseHTTPRequestHandler):
    def _send_headers(self, status=200, content_type="text/html; charset=utf-8"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        self.send_header("Pragma", "no-cache")
        self.end_headers()

    def do_GET(self):
      path = urlparse(self.path).path

      if path == "/" or path == "/index.html":
        self._send_headers()
        self.wfile.write(INDEX_HTML.encode("utf-8"))
        return

      if path == "/state":
        with _LATEST_IMAGE_LOCK:
          has_frame = _LATEST_IMAGE_BYTES is not None
          payload = {
            "version": _LATEST_IMAGE_VERSION,
            "updated_at": _LATEST_IMAGE_UPDATED_AT,
            "has_frame": has_frame,
          }

        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_headers(200, "application/json; charset=utf-8")
        self.wfile.write(body)
        return

      if path == "/image":
        with _LATEST_IMAGE_LOCK:
          data = _LATEST_IMAGE_BYTES

        if data is None:
          data = _PLACEHOLDER_IMAGE_BYTES

        self._send_headers(200, "image/jpeg")
        self.wfile.write(data)
        return

      self._send_headers(404, "text/plain; charset=utf-8")
      self.wfile.write("not found".encode("utf-8"))

    def log_message(self, format, *args):
        return


def _print_startup_banner(host, port, image_path, mode):
    image_exists = "是" if image_path.exists() else "否"
    print("=" * 58, flush=True)
    print(f"OCR 预览服务已启动（{mode}）", flush=True)
    print(f"访问地址: http://{host}:{port}", flush=True)
    print(f"图片来源: {image_path}", flush=True)
    print(f"启动时图片是否存在: {image_exists}", flush=True)
    print("提示: 保持 OCR 主程序运行即可自动刷新", flush=True)
    print("=" * 58, flush=True)


def update_preview_image(image_bgr):
    """更新预览服务内存中的最新图片。"""
    if image_bgr is None:
        return False

    success, buffer = cv2.imencode(".jpg", image_bgr)
    if not success:
        return False

    with _LATEST_IMAGE_LOCK:
        global _LATEST_IMAGE_BYTES, _LATEST_IMAGE_VERSION, _LATEST_IMAGE_UPDATED_AT
        _LATEST_IMAGE_BYTES = buffer.tobytes()
        _LATEST_IMAGE_VERSION += 1
        _LATEST_IMAGE_UPDATED_AT = int(time.time() * 1000)

    print(f"[PREVIEW] frame updated version={_LATEST_IMAGE_VERSION} bytes={len(_LATEST_IMAGE_BYTES)}", flush=True)
    return True


def start_preview_server_in_background(host=HOST, port=PORT):
    """在后台线程启动预览服务。成功返回 server，失败返回 None。"""
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    try:
        server = ThreadingHTTPServer((host, port), PreviewHandler)
    except OSError as e:
        print(f"[PREVIEW] 启动失败: {e}", flush=True)
        return None

    thread = threading.Thread(target=server.serve_forever, daemon=True, name="preview-server")
    thread.start()
    _print_startup_banner(host, port, LATEST_IMAGE, mode="内嵌模式")
    return server


def main():
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer((HOST, PORT), PreviewHandler)
    _print_startup_banner(HOST, PORT, LATEST_IMAGE, mode="独立模式")
    print("提示: 按 Ctrl+C 停止服务", flush=True)
    try:
      server.serve_forever()
    except KeyboardInterrupt:
      pass
    finally:
      server.shutdown()
      server.server_close()
      print("预览服务已停止", flush=True)


if __name__ == "__main__":
    main()
