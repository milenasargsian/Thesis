"""Session recording shared by the Streamlit app (and usable from scripts): same on-disk format as collect.py.

    data/<session>/meta.json, clicks.jsonl, frames/NNNN_KK.jpg
"""
from __future__ import annotations

import json
import re
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

GRID = (0.08, 0.5, 0.92)


def build_plan(rounds: int = 2, n_test: int = 20, probe_min: float = 0.0, probe_every_s: float = 20.0, seed: int = 0) -> list[dict]:
    """Calibration dots (3x3 grid x rounds, shuffled), random test dots, optional timed probe dots (long session)."""
    rng = np.random.default_rng(seed)
    plan = []
    for _ in range(max(1, rounds)):
        for g in rng.permutation(9):
            plan.append({"phase": "calib", "grid_id": int(g), "u": GRID[int(g) % 3], "v": GRID[int(g) // 3]})
    prev = np.array([0.5, 0.5])
    while sum(p["phase"] == "test" for p in plan) < n_test:
        p = np.array([rng.uniform(0.06, 0.94), rng.uniform(0.08, 0.92)])
        if np.hypot((p[0] - prev[0]) * 1.7, p[1] - prev[1]) >= 0.35:        # consecutive dots far apart
            plan.append({"phase": "test", "grid_id": -1, "u": float(p[0]), "v": float(p[1])}); prev = p
    for _ in range(int(probe_min * 60 / probe_every_s) if probe_min > 0 else 0):
        plan.append({"phase": "probe", "grid_id": -1, "u": float(rng.uniform(0.06, 0.94)), "v": float(rng.uniform(0.08, 0.92)),
                     "wait_s": float(probe_every_s)})
    return plan


class FrameRing:
    """Thread-safe ring of the most recent webcam frames (JPEG), filled from the WebRTC callback."""

    def __init__(self, seconds: float = 2.0, quality: int = 92):
        self.seconds, self.quality = seconds, quality
        self._buf: deque = deque()
        self._lock = threading.Lock()
        self.last_t = 0.0
        self.count = 0
        self.size = (0, 0)

    def push(self, bgr: np.ndarray, t: float | None = None) -> None:
        t = time.time() if t is None else t
        ok, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        if not ok:
            return
        with self._lock:
            self._buf.append((t, jpg.tobytes()))
            while self._buf and self._buf[0][0] < t - self.seconds:
                self._buf.popleft()
            self.last_t, self.count, self.size = t, self.count + 1, bgr.shape[1::-1]

    def window(self, t0: float, t1: float) -> list[tuple[float, bytes]]:
        with self._lock:
            return [(t, j) for t, j in self._buf if t0 <= t <= t1]

    def fps(self) -> float:
        with self._lock:
            ts = [t for t, _ in self._buf]
        return (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 2 and ts[-1] > ts[0] else 0.0

    def age(self) -> float:
        return time.time() - self.last_t if self.last_t else float("inf")


class SessionWriter:
    def __init__(self, root: str | Path, meta: dict):
        participant = re.sub(r"[^A-Za-z0-9_\-]", "", str(meta.get("participant", "p0")))[:24] or "p0"
        self.sid = f"{participant}_{time.strftime('%Y%m%d_%H%M%S')}"
        self.dir = Path(root) / self.sid
        (self.dir / "frames").mkdir(parents=True, exist_ok=True)
        meta = {**meta, "session": self.sid}
        (self.dir / "meta.json").write_text(json.dumps(meta, indent=2))
        self.n = 0

    def add_click(self, step: dict, click: dict, frames: list[tuple[float, bytes]], t_click: float) -> int:
        """frames: (unix time, jpeg bytes). dt_ms is relative to the moment the click was registered."""
        names = []
        for k, (t, jpg) in enumerate(frames):
            name = f"{self.n:04d}_{k:02d}.jpg"
            (self.dir / "frames" / name).write_bytes(jpg)
            names.append({"file": name, "dt_ms": round((t - t_click) * 1000)})
        rec = {"idx": self.n, "phase": step["phase"], "grid_id": step["grid_id"], "target": {"u": step["u"], "v": step["v"]},
               "click": click, "viewport": {"w": 1, "h": 1}, "t_ms": round(t_click * 1000), "frames": names, "webgazer": None}
        with (self.dir / "clicks.jsonl").open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        self.n += 1
        return len(names)


def draw_screen(w: int, h: int, step: dict | None, hit: bool = False, text: str = "") -> np.ndarray:
    """RGB image of the dot area (what the participant clicks in the Streamlit app)."""
    img = np.full((h, w, 3), 26, np.uint8)
    if step is not None:
        c = (int(step["u"] * w), int(step["v"] * h))
        col = (80, 200, 80) if hit else (230, 60, 60)
        cv2.circle(img, c, 22, col, 3); cv2.circle(img, c, 3, (255, 255, 255), -1)
    if text:
        for i, line in enumerate(text.split("\n")):
            cv2.putText(img, line, (30, h // 2 + 34 * i - 17), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (225, 225, 225), 2, cv2.LINE_AA)
    return img
