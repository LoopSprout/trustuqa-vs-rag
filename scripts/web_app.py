"""Tiny local web server for the cloud-API demo.

Usage:
    python scripts/web_app.py [--port 8765] [--host 127.0.0.1]

Open http://127.0.0.1:8765 in a browser.

Security notes:
- binds to localhost by default;
- API keys are received per request, forwarded to the Base URL you entered,
  and are NOT written to project files (request bodies are not logged).
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.web_service import DemoService  # noqa: E402

SERVICE: DemoService
WEB_DIR = ROOT / "web"


class Handler(BaseHTTPRequestHandler):
    server_version = "TrustUQADemo/1.0"

    def log_message(self, fmt, *args):  # keep console quiet but useful
        sys.stderr.write("[web] " + (fmt % args) + "\n")

    # ------------------------------------------------------------------ helpers
    def _send_json(self, obj, status: int = 200) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path) -> None:
        if not path.is_file():
            self._send_json({"ok": False, "error": "not found"}, status=404)
            return
        body = path.read_bytes()
        ctype = {
            ".html": "text/html; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".js": "application/javascript; charset=utf-8",
            ".png": "image/png",
            ".svg": "image/svg+xml",
        }.get(path.suffix.lower(), "application/octet-stream")
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self):
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = 0
        if n <= 0 or n > 2_000_000:
            return {}
        raw = self.rfile.read(n)
        try:
            data = json.loads(raw.decode("utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    # ------------------------------------------------------------------ GET
    def do_GET(self):
        try:
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                self._send_file(WEB_DIR / "index.html")
            elif path == "/api/health":
                self._send_json({"ok": True, "service": "trustuqa-vs-rag demo"})
            elif path == "/api/questions":
                self._send_json({"ok": True, "questions": SERVICE.public_questions()})
            elif path == "/api/job_status":
                self._send_json(SERVICE.job_status())
            else:
                self._send_json({"ok": False, "error": "not found"}, status=404)
        except Exception as e:
            traceback.print_exc()
            self._send_json({"ok": False, "error": str(e)}, status=500)

    # ------------------------------------------------------------------ POST
    def do_POST(self):
        try:
            path = urlparse(self.path).path
            data = self._read_json()
            if path == "/api/chat_test":
                result = SERVICE.test_connection(data)
            elif path == "/api/run":
                result = SERVICE.run_single(data)
            elif path == "/api/smoke_eval":
                result = SERVICE.run_smoke_eval(data)
            elif path == "/api/full_eval":
                result = SERVICE.start_full_eval(data)
            else:
                self._send_json({"ok": False, "error": "not found"}, status=404)
                return
            self._send_json(result)
        except Exception as e:
            traceback.print_exc()
            self._send_json({"ok": False, "error": str(e)}, status=500)


def main() -> int:
    global SERVICE
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    print("Loading benchmark / TrustUQA core ...", flush=True)
    SERVICE = DemoService(ROOT)
    ThreadingHTTPServer.allow_reuse_address = True
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}"
    print("=" * 60)
    print("TrustUQA vs RAG · 云端 API 试验台已启动")
    print(f"在浏览器打开：{url}")
    print("按 Ctrl+C 停止")
    print("=" * 60, flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
