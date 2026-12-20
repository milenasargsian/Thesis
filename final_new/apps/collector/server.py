"""Data collection: records the webcam while the browser page runs the dot protocol.

    python apps/collector/server.py              # then open http://127.0.0.1:8000 in Chrome / Edge
    python apps/collector/server.py --camera 1   # another webcam
    python apps/collector/server.py --camera path/to/video.mp4   # a video file instead (testing)

Writes data/<participant>_<date>_<time>/ : meta.json, events.jsonl, video.mp4, frames.csv
Web pages for the web task are served from webapps/<page>/ (same origin, so the page layout can be logged).
http://127.0.0.1:8000/inventory saves a page's element list for the LLM (webapps/<page>/inventory.json).
Every event gets the SERVER clock time when it arrives, the same clock as the video frames.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import csv
import json
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import uvicorn
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


class Camera(threading.Thread):
    def __init__(self, source: str, width: int, height: int):
        super().__init__(daemon=True)
        self.is_file = not source.isdigit()
        self.cap = cv2.VideoCapture(source if self.is_file else int(source))
        if not self.is_file:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
        if not self.cap.isOpened():
            raise SystemExit(f"Cannot open camera '{source}'. Close other apps using it, or try --camera 1.")
        self.lock = threading.Lock()
        self.latest = None
        self.fps = 0.0
        self.writer = None
        self.n = 0

    def run(self):
        last = time.time()
        while True:
            ok, frame = self.cap.read()
            if self.is_file:                       # play a file at ~30 fps and loop it
                if not ok:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                time.sleep(max(0.0, 1 / 30 - (time.time() - last)))
            if not ok:
                time.sleep(0.01)
                continue
            t = time.time()
            self.fps = 0.95 * self.fps + 0.05 / max(t - last, 1e-3) if self.fps else 1 / max(t - last, 1e-3)
            last = t
            with self.lock:
                self.latest = frame
                if self.writer is not None:
                    self.writer.write(frame)
                    self.rows.writerow([self.n, f"{t:.4f}"])
                    self.n += 1

    def start_recording(self, folder: Path):
        while self.latest is None:
            time.sleep(0.05)
        h, w = self.latest.shape[:2]
        with self.lock:
            self.writer = cv2.VideoWriter(str(folder / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), round(self.fps) or 30, (w, h))
            self._f = open(folder / "frames.csv", "w", newline="")
            self.rows = csv.writer(self._f)
            self.rows.writerow(["frame", "t"])
            self.n = 0
        return w, h

    def stop_recording(self) -> int:
        with self.lock:
            if self.writer is not None:
                self.writer.release()
                self._f.close()
            self.writer = None
            return self.n


app = FastAPI()
cam: Camera
DATA: Path
state = {"dir": None, "events": None, "meta": None}


WEBAPPS = ROOT / "webapps"
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
app.mount("/webapps", StaticFiles(directory=WEBAPPS, html=True), name="webapps")


@app.get("/")
def page():
    return FileResponse(HERE / "static" / "index.html")


@app.get("/inventory")
def inventory_page():
    return FileResponse(HERE / "static" / "inventory.html")


@app.get("/api/webapps")
def webapps():
    """Every folder in webapps/ with an index.html and a config.json is a page the study can show."""
    out = []
    for d in sorted(WEBAPPS.iterdir()):
        if (d / "index.html").exists() and (d / "config.json").exists():
            cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
            if "goal_instruction" not in cfg:              # not a study page (e.g. the live demo shop)
                continue
            out.append({"page": d.name, **cfg, "has_inventory": (d / "inventory.json").exists()})
    return out


@app.post("/api/inventory/{page}")
async def save_inventory(page: str, request: Request):
    d = WEBAPPS / page
    if not page.replace("-", "").replace("_", "").isalnum() or not d.is_dir():
        raise HTTPException(404, "unknown page")
    inv = await request.json()
    (d / "inventory.json").write_text(json.dumps(inv, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[collector] saved {d / 'inventory.json'} ({len(inv.get('elements', []))} elements)")
    return {"saved": str(d / "inventory.json"), "elements": len(inv.get("elements", []))}


def handle(msg: dict) -> dict | None:
    typ = msg.get("type")
    now = time.time()
    if typ == "start":
        pid = "".join(c for c in str(msg.get("participant", "p")) if c.isalnum() or c in "-_")[:24] or "p"
        folder = DATA / f"{pid}_{datetime.now():%Y%m%d_%H%M%S}"
        folder.mkdir(parents=True)
        w, h = cam.start_recording(folder)
        meta = {k: v for k, v in msg.items() if k != "type"}
        meta.update({"participant": pid, "started": now, "camera": {"w": w, "h": h, "fps": round(cam.fps, 1)}})
        (folder / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        state.update(dir=folder, events=open(folder / "events.jsonl", "w", encoding="utf-8"), meta=meta)
        return {"type": "started", "folder": str(folder)}
    if typ == "event" and state["events"]:
        ev = {**msg["event"], "t": now}
        state["events"].write(json.dumps(ev, ensure_ascii=False) + "\n")
        state["events"].flush()
        return None
    if typ == "stop" and state["dir"]:
        n = cam.stop_recording()
        state["events"].close()
        meta = {**state["meta"], "ended": now, "n_frames": n}
        (state["dir"] / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        folder = state["dir"]
        state.update(dir=None, events=None, meta=None)
        print(f"[collector] saved {folder} ({n} frames)")
        return {"type": "stopped", "folder": str(folder), "frames": n}
    return None


@app.websocket("/ws")
async def ws(sock: WebSocket):
    await sock.accept()

    async def preview():                           # small camera preview while setting up
        while True:
            if state["dir"] is None and cam.latest is not None:
                small = cv2.resize(cam.latest, (320, 240))
                jpg = base64.b64encode(cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 70])[1]).decode()
                await sock.send_text(json.dumps({"type": "preview", "jpg": jpg, "fps": round(cam.fps, 1)}))
            await asyncio.sleep(0.12)

    task = asyncio.create_task(preview())
    try:
        while True:
            reply = handle(json.loads(await sock.receive_text()))
            if reply:
                await sock.send_text(json.dumps(reply))
    except WebSocketDisconnect:
        if state["dir"] is not None:               # page closed mid-session: keep what was recorded
            handle({"type": "stop"})
    finally:
        task.cancel()


def main():
    global cam, DATA
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", default="0")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    DATA = Path(a.data)
    DATA.mkdir(parents=True, exist_ok=True)
    cam = Camera(a.camera, a.width, a.height)
    cam.start()
    print(f"Open http://127.0.0.1:{a.port} in Chrome or Edge. Sessions go to {DATA}")
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
