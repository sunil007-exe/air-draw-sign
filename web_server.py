"""Local web server for the browser UI (http://localhost:8000).

Serves index.html and the MediaPipe model, and exposes a small JSON API:
  GET  /api/health     server + offline-TTS status
  GET  /api/gestures   gesture dictionary and tunable settings from config.py
  POST /api/speak      {"text": "..."}      speak with offline pyttsx3
  POST /api/drawings   {"image": "data:image/png;base64,..."}  save to drawings/
Bound to 127.0.0.1 only; nothing leaves your machine.
"""
import argparse
import base64
import binascii
import datetime
import json
import mimetypes
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import config as C
from tts_engine import TTSEngine

MAX_BODY = 8 * 1024 * 1024
STATIC = {
    "/": "index.html",
    "/index.html": "index.html",
    "/hand_landmarker.task": "hand_landmarker.task",
}
mimetypes.add_type("application/octet-stream", ".task")
mimetypes.add_type("text/javascript", ".mjs")

tts = None
try:
    import pyttsx3  # noqa: F401
    tts = TTSEngine()
except Exception:
    tts = None


def gesture_payload():
    return {
        "gestures": [
            {"key": k, **{f: C.GESTURES[k][f] for f in ("id", "name", "word", "speech", "control")},
             "pattern": list(C.GESTURES[k]["pattern"])}
            for k in C.GESTURE_KEYS_ORDER
        ],
        "settings": {
            "holdSeconds": C.HOLD_SECONDS, "cooldownSeconds": C.COOLDOWN_SECONDS,
            "voteWindow": C.VOTE_WINDOW, "minDetection": C.MIN_DETECTION_CONFIDENCE,
            "minTracking": C.MIN_TRACKING_CONFIDENCE, "pinchRatio": C.PINCH_RATIO,
            "pinchRelease": C.PINCH_RELEASE_RATIO, "smoothPoints": C.SMOOTH_POINTS,
            "brushThickness": C.BRUSH_THICKNESS, "maxWords": C.MAX_WORDS,
            "thumbDirMin": C.THUMB_DIR_MIN,
        },
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "AirDraw/1.0"

    def log_message(self, fmt, *args):  # quiet console
        pass

    # ---- helpers -----------------------------------------------------------
    def _send(self, code, body=b"", ctype="application/json", extra=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code, obj):
        self._send(code, json.dumps(obj).encode("utf-8"))

    def _same_origin(self):
        origin = self.headers.get("Origin")
        return origin is None or urlparse(origin).netloc == self.headers.get("Host")

    def _file(self, path):
        if not path.is_file():
            return self._json(404, {"error": f"{path.name} not found"})
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype == "text/javascript":
            ctype += "; charset=utf-8"
        self._send(200, path.read_bytes(), ctype)

    # ---- routes ------------------------------------------------------------
    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/health":
            return self._json(200, {"ok": True, "tts": tts is not None and tts.error is None,
                                    "ttsError": tts.error if tts else "pyttsx3 is not installed"})
        if path == "/api/gestures":
            return self._json(200, gesture_payload())
        if path in STATIC:
            return self._file(C.BASE_DIR / STATIC[path])
        if path.startswith("/vendor/") and "/" not in path[len("/vendor/"):] and ".." not in path:
            return self._file(C.BASE_DIR / "vendor" / path[len("/vendor/"):])
        if path.startswith("/vendor/wasm/") and ".." not in path:
            return self._file(C.BASE_DIR / "vendor" / "wasm" / path[len("/vendor/wasm/"):])
        self._json(404, {"error": "not found"})

    def _body(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = -1
        if length < 0 or length > MAX_BODY:
            self._json(413, {"error": "body too large"})
            return None
        try:
            return json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self._json(400, {"error": "invalid JSON"})
            return None

    def do_POST(self):
        if not self._same_origin():
            return self._json(403, {"error": "cross-origin request refused"})
        path = urlparse(self.path).path
        data = self._body()
        if data is None:
            return
        if path == "/api/speak":
            text = str(data.get("text", "")).strip()[:1000]
            if not text:
                return self._json(400, {"error": "text is empty"})
            if tts is None:
                return self._json(503, {"error": "offline speech unavailable (pip install pyttsx3)"})
            tts.speak(text)
            return self._json(202, {"ok": True})
        if path == "/api/drawings":
            image = str(data.get("image", ""))
            prefix = "data:image/png;base64,"
            if not image.startswith(prefix):
                return self._json(400, {"error": "expected a PNG data URL"})
            try:
                raw = base64.b64decode(image[len(prefix):], validate=True)
            except (binascii.Error, ValueError):
                return self._json(400, {"error": "invalid base64"})
            if not raw.startswith(b"\x89PNG"):
                return self._json(400, {"error": "not a PNG"})
            C.DRAWINGS_DIR.mkdir(exist_ok=True)
            name = f"airdraw_{datetime.datetime.now():%Y%m%d_%H%M%S}.png"
            (C.DRAWINGS_DIR / name).write_bytes(raw)
            return self._json(201, {"ok": True, "file": f"drawings/{name}"})
        self._json(404, {"error": "not found"})


def main():
    p = argparse.ArgumentParser(description="AirDraw web interface")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--no-browser", action="store_true")
    a = p.parse_args()
    try:
        server = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    except OSError as exc:
        raise SystemExit(f"Cannot start on port {a.port}: {exc}. Try --port {a.port + 1}")
    url = f"http://localhost:{a.port}"
    print(f"AirDraw web interface running at {url}  (Ctrl+C to stop)")
    if not (C.BASE_DIR / "hand_landmarker.task").exists():
        print("Warning: hand_landmarker.task is missing - the camera view cannot track hands.")
    if tts is None:
        print("Note: pyttsx3 not installed - the browser will use its own speech voice instead.")
    if not a.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
        if tts:
            tts.stop()


if __name__ == "__main__":
    main()
