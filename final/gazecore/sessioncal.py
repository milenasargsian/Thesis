"""Calibrate one model for one session, so the same mapping can be used on any frames of that session.

Used by pipelines/02_evaluate.py (test dots) and pipelines/05_web_report.py (the web page task):
both get exactly the same calibration.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .calibration import AngleCorrector, ScreenMapper, fit_screen_signs, model_inputs
from .geometry import angles_to_vector, fit_convention
from .models import INFOS
from .session import Session

CTX_COLS = ["eye_x_cm", "eye_y_cm", "eye_z_cm", "head_rx", "head_ry", "head_rz", "brightness"]


def load_context(s: Session, prefix: str = "", scale: float | None = None) -> pd.DataFrame:
    """features/<prefix>context.npz as a table, eye position rescaled (see frame_table)."""
    z = np.load(s.features_dir / f"{prefix}context.npz")
    ctx = pd.DataFrame(z["ctx"], columns=CTX_COLS)
    ctx.insert(0, "frame", z["frame"])
    if scale is None:
        # ptgaze assumes focal length = image width, which scales all distances by an unknown factor.
        # Fix it per session so the median eye distance equals the measured viewing distance.
        med_z = np.nanmedian(ctx.eye_z_cm)
        scale = s.distance_cm / med_z if np.isfinite(med_z) and med_z > 0 else 1.0
    ctx[["eye_x_cm", "eye_y_cm", "eye_z_cm"]] *= scale
    ctx.attrs["eye_scale"] = scale
    return ctx


def frame_table(s: Session) -> pd.DataFrame:
    """One row per extracted frame that falls in a VALID dot window, with context."""
    ctx = load_context(s)
    fr = s.frames.merge(ctx, on="frame")
    rows = []
    for d in s.dots:
        if not d.valid:
            continue
        w0, w1 = d.window
        m = fr[(fr.t >= w0) & (fr.t <= w1)].copy()
        m["dot_id"], m["phase"], m["block"], m["minutes"] = d.dot_id, d.phase, d.block, d.t_from_calib_min
        m["tx"], m["ty"] = d.x_cm, d.y_cm
        rows.append(m)
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    out.attrs["eye_scale"] = ctx.attrs["eye_scale"]
    return out


def model_features(s: Session, key: str, frames: np.ndarray, prefix: str = "") -> tuple[np.ndarray, np.ndarray]:
    """Model output for the given frame numbers (NaN where missing) and ms per frame."""
    z = np.load(s.features_dir / f"{prefix}{key}.npz")
    row = pd.Series(np.arange(len(z["frame"])), index=z["frame"])
    r = row.reindex(frames).to_numpy()
    has = np.isfinite(r)
    F = np.full((len(frames), z["F"].shape[1]), np.nan)
    F[has] = z["F"][r[has].astype(int)]
    return F, z["ms"]


class ModelCalibration:
    """Fits one model on chosen dots of one session; .predict / .raw map any frames to screen cm."""

    def __init__(self, s: Session, key: str, method: str = "geometric"):
        self.s, self.key, self.method = s, key, method
        self.info = INFOS[key]
        self.conv = (False, -1, -1)
        self.signs = None
        self.mapper = None

    def fit(self, F: np.ndarray, eye: np.ndarray, target: np.ndarray, groups: np.ndarray, use: np.ndarray):
        scr, kind = self.s.screen, self.info.kind
        if kind == "angles":
            self.conv, _ = fit_convention(F[use], scr.true_gaze(eye, target)[use])   # sign/order rule from these dots only
        elif kind == "screen":
            self.signs, self._to_cm = fit_screen_signs(F[use], target[use], scr)
        if kind == "angles" and self.method == "geometric":
            self.mapper = AngleCorrector(scr, self.conv).fit(F[use], eye[use], target[use], groups[use])
        else:
            X = model_inputs(kind, F, eye, scr, self.conv)
            self.mapper = ScreenMapper(kind).fit(X[use], target[use], groups[use])
        return self

    def predict(self, F: np.ndarray, eye: np.ndarray) -> np.ndarray:
        if self.info.kind == "angles" and self.method == "geometric":
            return self.mapper.predict(F, eye)
        return self.mapper.predict(model_inputs(self.info.kind, F, eye, self.s.screen, self.conv))

    def raw(self, F: np.ndarray, eye: np.ndarray) -> np.ndarray:
        """Uncalibrated screen point (angle models: gaze ray x screen; WebEyeTrack: its own point)."""
        if self.info.kind == "angles":
            return self.s.screen.intersect(eye, angles_to_vector(F, self.conv))
        if self.info.kind == "screen":
            return self._to_cm(F)
        return np.full((len(F), 2), np.nan)

    @property
    def convention_json(self) -> str | None:
        if self.info.kind == "angles":
            return json.dumps(self.conv)
        if self.info.kind == "screen":
            return json.dumps(self.signs)
        return None
