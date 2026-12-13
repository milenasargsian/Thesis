"""Local server for the data-collection page.

    python collect.py            # then open http://localhost:8765 in Chrome

It serves collector/index.html and stores everything the page sends under
data/<session_id>/ :

    meta.json        participant, conditions, screen size, distance
    clicks.jsonl     one line per click (target position, click position, WebGazer output)
    frames/*.jpg     webcam frames around each click

Only the standard library is used. The server listens on 127.0.0.1 only.
"""
from __future__ import annotations

import base64
import json
import re
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).parent.resolve()
DATA = ROOT / "data"
PAGE = ROOT / "collector" / "index.html"
SESSION_RE = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")
DATA_URL_RE = re.compile(r"^data:image/jpeg;base64,")


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj) -> None:
        self._send(code, json.dumps(obj).encode())

    def _read_json(self):
        n = int(self.headers.get("Content-Length", "0"))
        return json.loads(self.rfile.read(n) or b"{}")

    def do_GET(self) -> None:  # noqa: N802
        if self.path in ("/", "/index.html"):
            self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self) -> None:  # noqa: N802
        try:
            if self.path == "/api/session":
                meta = self._read_json()
                participant = re.sub(r"[^A-Za-z0-9_\-]", "", str(meta.get("participant", "p0")))[:24] or "p0"
                sid = f"{participant}_{time.strftime('%Y%m%d_%H%M%S')}"
                (DATA / sid / "frames").mkdir(parents=True, exist_ok=True)
                meta["session"] = sid
                (DATA / sid / "meta.json").write_text(json.dumps(meta, indent=2))
                print(f"[collect] new session {sid}")
                self._json(200, {"session": sid})
            elif self.path == "/api/click":
                msg = self._read_json()
                sid = str(msg["session"])
                if not SESSION_RE.match(sid) or not (DATA / sid).is_dir():
                    return self._json(400, {"error": "bad session"})
                idx = int(msg["idx"])
                names = []
                for k, fr in enumerate(msg.get("frames", [])):
                    if not DATA_URL_RE.match(fr["jpg"]):
                        continue
                    name = f"{idx:04d}_{k:02d}.jpg"
                    (DATA / sid / "frames" / name).write_bytes(base64.b64decode(fr["jpg"].split(",", 1)[1]))
                    names.append({"file": name, "dt_ms": fr["dt"]})
                rec = {k: v for k, v in msg.items() if k not in ("frames", "session")}
                rec["frames"] = names
                with (DATA / sid / "clicks.jsonl").open("a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                self._json(200, {"ok": True, "frames": len(names)})
            else:
                self._json(404, {"error": "unknown endpoint"})
        except Exception as exc:  # report to the page instead of crashing the server
            print("[collect] error:", exc, file=sys.stderr)
            self._json(500, {"error": str(exc)})

    def log_message(self, *_args) -> None:  # keep the console quiet
        pass


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    DATA.mkdir(exist_ok=True)
    print(f"Open http://localhost:{port} in Chrome (Ctrl+C to stop). Data goes to {DATA}")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
