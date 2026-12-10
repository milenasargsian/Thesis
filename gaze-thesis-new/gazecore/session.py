"""One recorded session = one folder written by apps/collector/server.py:

    meta.json        participant, screen size (px and cm), viewing distance, camera position
    events.jsonl     what the page showed and when (dots, letters, key presses), server timestamps
    video.mp4        the webcam stream
    frames.csv       video frame number -> timestamp
    features/        written by pipelines/01_extract.py (one .npz per model + context.npz)

This module turns the event log into "dots": for every dot, its true position and the time window
in which the participant was looking at it.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .geometry import Screen

# The eyes need ~200-400 ms to land on a new dot and settle; the frames just before the key press
# can already be moving away. Only frames inside [onset + SETTLE, response - BEFORE_KEY] count.
SETTLE_S = 0.5
BEFORE_KEY_S = 0.1
MAX_WINDOW_S = 2.5


@dataclass
class Dot:
    dot_id: str
    phase: str            # "calib", "val" or "probe"
    block: int            # drift block number (0 for calib / val)
    x_cm: float           # true position on the screen
    y_cm: float
    t_on: float
    t_end: float          # end of the usable window
    valid: bool           # participant pressed the right letter
    t_from_calib_min: float = 0.0   # minutes since calibration ended (for drift)

    @property
    def window(self) -> tuple[float, float]:
        return self.t_on + SETTLE_S, min(self.t_end, self.t_on + SETTLE_S + MAX_WINDOW_S)


class Session:
    def __init__(self, folder: str | Path):
        self.dir = Path(folder)
        self.sid = self.dir.name
        self.meta = json.loads((self.dir / "meta.json").read_text(encoding="utf-8"))
        self.events = [json.loads(l) for l in (self.dir / "events.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        s = self.meta["screen"]
        self.screen = Screen(float(s["w_cm"]), float(s["h_cm"]), float(self.meta.get("cam_above_cm", 0.8)))
        self.distance_cm = float(self.meta.get("distance_cm", 60))
        self.dots = self._parse_dots()

    # ------------------------------------------------------------ frames
    @property
    def frames(self) -> pd.DataFrame:
        return pd.read_csv(self.dir / "frames.csv")       # columns: frame, t

    @property
    def video(self) -> Path:
        return self.dir / "video.mp4"

    @property
    def features_dir(self) -> Path:
        d = self.dir / "features"
        d.mkdir(exist_ok=True)
        return d

    # ------------------------------------------------------------ dots
    def _parse_dots(self) -> list[Dot]:
        on, out = {}, []
        calib_end = None
        for e in self.events:
            typ = e.get("type")
            if typ == "dot_on":
                on[e["dot"]] = e
            elif typ == "key" and e.get("correct") and e["dot"] in on:
                on[e["dot"]]["t_key"] = e["t"]
            elif typ == "dot_off" and e["dot"] in on:
                d = on.pop(e["dot"])
                vw, vh = d["vw"], d["vh"]
                # the page reports the dot in viewport pixels; full screen means viewport = screen
                x_cm = d["x_px"] / vw * self.screen.w_cm
                y_cm = d["y_px"] / vh * self.screen.h_cm
                t_end = d.get("t_key", e["t"]) - BEFORE_KEY_S
                out.append(Dot(e["dot"], d["phase"], int(d.get("block", 0)), x_cm, y_cm, d["t"], t_end,
                               bool(e.get("valid", "t_key" in d))))
                if d["phase"] == "calib":
                    calib_end = e["t"]
        for d in out:
            if calib_end is not None:
                d.t_from_calib_min = (d.t_on - calib_end) / 60.0
        return out

    def dots_df(self) -> pd.DataFrame:
        return pd.DataFrame([{**vars(d), "w0": d.window[0], "w1": d.window[1]} for d in self.dots])

    def frames_in_windows(self, stride: int = 1, margin_s: float = 0.0) -> np.ndarray:
        """Video frame numbers inside any dot window (what 01_extract processes)."""
        fr = self.frames
        keep = np.zeros(len(fr), bool)
        for d in self.dots:
            w0, w1 = d.window
            keep |= (fr.t.values >= w0 - margin_s) & (fr.t.values <= w1 + margin_s)
        idx = fr.frame.values[keep]
        return idx[::stride] if stride > 1 else idx


def find_sessions(root: str | Path = "data") -> list[Session]:
    root = Path(root)
    return [Session(d) for d in sorted(root.iterdir()) if (d / "events.jsonl").exists() and (d / "meta.json").exists()] \
        if root.exists() else []
