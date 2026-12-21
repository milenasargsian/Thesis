"""Live demonstration: real-time webcam gaze on a web app, with a growing heat map per page.

    python apps/live/server.py                         ETH-XGaze, webcam 0
    python apps/live/server.py --model unigaze         more accurate, about 3 frames per second on a laptop CPU
    python apps/live/server.py --lan                   also reachable from other devices on the same network

Then open, in Chrome or Edge:
    http://127.0.0.1:8100/            on the laptop the person looks at (full screen): calibration, then the web app,
                                      by default side by side with its heat map
    http://127.0.0.1:8100/dashboard   on a second screen or projector (or afterwards): face with pupils + heat map of every page

Both pages talk to this server over websockets. The server owns the camera and the gaze model, fits
the calibration from the participant page's dot events, sends calibrated gaze points to the
participant page (which knows the scroll position and the page layout and turns them into page
coordinates), collects those page points per page, and forwards everything to the dashboards.
Every heat map is also saved to data_live/<start time>/session.json every 20 s and on exit, and the
results of each page (heat map picture, seconds per element, gaze points) to data_live/<start time>/pages/
(see apps/live/results.py; the dashboard's "Save page results" button saves them at once).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from apps.live import results  # noqa: E402
from apps.live.adaptive import CalibrationPool  # noqa: E402
from apps.live.engine import Camera, GazeEngine  # noqa: E402

WEBAPPS = ROOT / "webapps"

@asynccontextmanager
async def lifespan(_app):
    global loop
    loop = asyncio.get_running_loop()
    engine.on_gaze = gaze_from_engine
    tasks = [asyncio.ensure_future(autosave()), asyncio.ensure_future(stats())]
    yield
    for t in tasks:
        t.cancel()
    if state["pages"]:
        save()
        out = export_results()
        print(f"[live] saved {ROOT / 'data_live' / state['started'] / 'session.json'} and the page results in {out}")


app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
app.mount("/webapps", StaticFiles(directory=WEBAPPS, html=True), name="webapps")

engine: GazeEngine | None = None
loop: asyncio.AbstractEventLoop | None = None
participants: set[WebSocket] = set()
dashboards: set[WebSocket] = set()
state = {
    "started": time.strftime("%Y%m%d_%H%M%S"),
    "setup": None,            # screen and distance from the participant page
    "calibration": {"state": "not calibrated"},
    "pages": {},              # page id -> {id, name, url, page_w, page_h, vw, vh, elements, snapshot, points: [[x, y, w], ...]}
    "current": None,          # page id on screen now
    "view": None,             # {id, sx, sy, vw, vh}
    "rechecks": [],           # F3 quick rechecks: accuracy on 5 new dots before they were added, then refit
}
dots: dict[str, dict] = {}    # calibration dots of the current calibration round, by id
pool: CalibrationPool | None = None   # frames of every calibration dot (the engine keeps only the last 3000 frames)


# ------------------------------------------------------------------ pages
@app.get("/")
def participant():
    return FileResponse(HERE / "static" / "live.html")


@app.get("/dashboard")
def dashboard():
    return FileResponse(HERE / "static" / "dashboard.html")


@app.get("/favicon.ico")
def favicon():
    return Response(status_code=204)


@app.get("/webtask.js")
def webtask():
    """The element-logging script of the study; the live app carries its own copy so it also runs on its own."""
    f = HERE / "static" / "webtask.js"
    if not f.exists():
        f = ROOT / "apps" / "collector" / "static" / "webtask.js"
    return FileResponse(f, media_type="text/javascript")


@app.get("/api/apps")
def apps():
    """Web apps that can be shown: folders in webapps/ with an index.html."""
    out = []
    for d in sorted(WEBAPPS.iterdir()):
        if (d / "index.html").exists():
            cfg = json.loads((d / "config.json").read_text(encoding="utf-8")) if (d / "config.json").exists() else {}
            out.append({"app": d.name, "title": cfg.get("title", d.name), "live_default": bool(cfg.get("live_default"))})
    return out


@app.get("/api/export")
def export():
    return JSONResponse(snapshot_state(with_images=False))


@app.post("/api/save_results")
async def save_results():
    if not state["pages"]:
        return JSONResponse({"ok": False, "reason": "no pages yet"})
    save()
    out = await asyncio.to_thread(export_results)
    return JSONResponse({"ok": True, "folder": str(out), "pages": len(state["pages"])})


@app.get("/video.mjpg")
async def video():
    async def frames():
        last = None
        while True:
            jpg = engine.frame_jpeg() if engine else None
            if jpg is not None and jpg is not last:
                last = jpg
                yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n"
            await asyncio.sleep(1 / 20)
    return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")


# ------------------------------------------------------------------ helpers
def snapshot_state(with_images: bool = True) -> dict:
    pages = {}
    for pid, p in state["pages"].items():
        q = dict(p)
        if not with_images:
            q.pop("snapshot", None)
        q["seconds"] = round(sum(pt[2] for pt in p["points"]), 2)
        pages[pid] = q
    return {**state, "pages": pages, "model": engine.info.name if engine else None,
            "model_key": engine.key if engine else None}


async def send(ws: WebSocket, msg: dict):
    try:
        await ws.send_text(json.dumps(msg))
    except Exception:  # noqa: BLE001 - a closed socket is removed by its own handler
        pass


async def to_dashboards(msg: dict):
    for ws in list(dashboards):
        await send(ws, msg)


async def to_participants(msg: dict):
    for ws in list(participants):
        await send(ws, msg)


def gaze_from_engine(msg: dict):
    """Called in the engine thread for every frame: hand the point to the event loop."""
    if loop is not None:
        loop.call_soon_threadsafe(asyncio.ensure_future, to_participants(msg))


def save():
    folder = ROOT / "data_live" / state["started"]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "session.json").write_text(json.dumps(snapshot_state(with_images=False)), encoding="utf-8")


def export_results():
    """Per-page results (heat map pictures, element times, points) into the session folder's pages/."""
    copy = {**state, "pages": {pid: {**p, "points": list(p["points"])} for pid, p in state["pages"].items()}}
    return results.export(copy, ROOT / "data_live" / state["started"])


async def autosave():
    exported = None
    while True:
        await asyncio.sleep(20)
        if state["pages"]:
            save()
            mark = sum(len(p["points"]) for p in state["pages"].values()), len(state["pages"])
            if mark != exported:                       # page results only when something changed
                await asyncio.to_thread(export_results)
                exported = mark


async def stats():
    while True:
        await asyncio.sleep(1)
        if engine:
            await to_dashboards({"type": "stats", "fps": round(engine.fps, 1), "face": round(engine.face_found, 2)})


# ------------------------------------------------------------------ calibration
async def handle_calibration(msg: dict, ws: WebSocket):
    typ, now = msg["type"], time.time()
    if typ == "calib_start":
        dots.clear()
        pool.clear()
        engine.calib = None
        state["calibration"] = engine.calib_info = {"state": "calibrating"}
    elif typ == "recheck_start":
        dots.clear()
    elif typ == "dot_on":
        dots[msg["dot"]] = {**msg, "t_on": now, "valid": False}
    elif typ == "key" and msg.get("correct") and msg["dot"] in dots:
        dots[msg["dot"]]["t_key"] = now
    elif typ == "dot_off" and msg["dot"] in dots:
        d = dots[msg["dot"]]
        d["valid"] = bool(msg.get("valid"))
        if d["valid"]:
            # the dot shrank for 1 s after the right letter while the person kept looking at it, so the window
            # ends when the dot disappears (GazeEngine.dot_samples ends it 0.1 s before "t_key")
            d["t_key"] = now
            d["n_frames"] = pool.collect(d)
    elif typ == "calib_fit":
        res = await asyncio.to_thread(pool.fit, {"calib", "head"}, True)
        if res["ok"]:
            ev = pool.evaluate({"check"})                        # held-out accuracy: check dots were not fitted
            res.update({"acc_deg": ev.get("acc_deg"), "acc_cm": ev.get("acc_cm"), "n_check": ev.get("n_dots")})
            res = {k: v for k, v in res.items() if v is not None}
            if ev.get("ok"):
                await asyncio.to_thread(pool.fit, {"calib", "head", "check"}, True)   # then use all dots
            summary = (f"{res['acc_deg']:.1f}° (about {res['acc_cm']:.1f} cm) on {res['n_check']} check dots"
                       if "acc_deg" in res else f"fitted on {res['n_dots']} dots")
            state["calibration"] = engine.calib_info = {"state": "calibrated", "summary": summary, **res}
        else:
            state["calibration"] = engine.calib_info = {"state": "failed", "summary": res["reason"], **res}
        await send(ws, {"type": "calib_result", **state["calibration"]})
        await to_dashboards({"type": "calibration", **state["calibration"]})
    elif typ == "recheck_fit":
        ev = pool.evaluate({msg["phase"]})                       # accuracy now, on dots not fitted yet
        if not ev.get("ok"):
            out = {"ok": False, "reason": "no usable frames on the new dots"}
        else:
            phases = {p["phase"] for p in pool.points}
            fit = await asyncio.to_thread(pool.fit, phases, False)
            out = {"ok": fit["ok"], "acc_deg": ev["acc_deg"], "acc_cm": ev["acc_cm"], "n_new": ev["n_dots"],
                   "n_dots": fit.get("n_dots"), "reason": fit.get("reason"), "t": now}
            state["rechecks"].append(out)
        await send(ws, {"type": "recheck_result", **out})
        await to_dashboards({"type": "recheck", **out})


# ------------------------------------------------------------------ websockets
@app.websocket("/ws/participant")
async def ws_participant(ws: WebSocket):
    await ws.accept()
    participants.add(ws)
    try:
        while True:
            msg = json.loads(await ws.receive_text())
            typ = msg.get("type")
            if typ == "setup":
                state["setup"] = msg
                engine.setup(msg["w_cm"], msg["h_cm"], msg["w_px"], msg["h_px"], msg["distance_cm"], msg["cam_above_cm"])
                await to_dashboards({"type": "setup", **msg})
            elif typ in ("calib_start", "recheck_start", "dot_on", "key", "dot_off", "calib_fit", "recheck_fit"):
                await handle_calibration(msg, ws)
            elif typ == "page":
                pid = msg["id"]
                old = state["pages"].get(pid)
                page = {k: msg[k] for k in ("id", "name", "url", "page_w", "page_h", "vw", "vh", "elements")}
                page["points"] = old["points"] if old else []
                page["snapshot"] = old.get("snapshot") if old else None
                if old:
                    page["name"] = old["name"]                   # a page keeps the name it got first
                state["pages"][pid] = page
                state["current"] = pid
                await to_dashboards({"type": "page", **{k: v for k, v in page.items() if k != "points"}, "new": old is None})
            elif typ == "snapshot" and msg["id"] in state["pages"]:
                state["pages"][msg["id"]]["snapshot"] = msg["image"]
                await to_dashboards(msg)
            elif typ == "view":
                state["view"] = msg
                await to_dashboards(msg)
            elif typ == "hit" and msg["id"] in state["pages"]:
                # every gaze sample on the app; only usable ones ("ok": not scrolling, on screen) count for the heat map
                if msg.get("status") == "ok":
                    state["pages"][msg["id"]]["points"].append([round(msg["x"], 1), round(msg["y"], 1), round(msg["w"], 3)])
                await to_dashboards(msg)
    except WebSocketDisconnect:
        pass
    finally:
        participants.discard(ws)


@app.websocket("/ws/dashboard")
async def ws_dashboard(ws: WebSocket):
    await ws.accept()
    dashboards.add(ws)
    await send(ws, {"type": "init", **snapshot_state()})
    try:
        while True:
            msg = json.loads(await ws.receive_text())
            if msg.get("type") == "reset" and msg.get("id") in state["pages"]:
                state["pages"][msg["id"]]["points"] = []
                await to_dashboards({"type": "reset", "id": msg["id"]})
            elif msg.get("type") == "reset_all":
                for p in state["pages"].values():
                    p["points"] = []
                await to_dashboards({"type": "reset_all"})
    except WebSocketDisconnect:
        pass
    finally:
        dashboards.discard(ws)


def main():
    global engine, pool
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", default="0", help="camera index, or a video file for testing")
    ap.add_argument("--model", default="ethxgaze", choices=["ethxgaze", "unigaze", "webeyetrack", "eyetrax", "l2cs", "gazetracking"])
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--lan", action="store_true", help="listen on all network interfaces (dashboard on another device)")
    ap.add_argument("--no-mirror", action="store_true", help="show the face image unmirrored")
    a = ap.parse_args()
    cam = Camera(a.camera)
    cam.start()
    engine = GazeEngine(cam, a.model, a.device, mirror=not a.no_mirror)
    pool = CalibrationPool(engine)
    engine.start()
    host = "0.0.0.0" if a.lan else "127.0.0.1"
    print(f"[live] participant view: http://127.0.0.1:{a.port}/     dashboard: http://127.0.0.1:{a.port}/dashboard")
    uvicorn.run(app, host=host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
