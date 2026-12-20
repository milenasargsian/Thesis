"""Calibration pool for the live demo: keeps the frames of every calibration point and refits on all of them.

The engine keeps only the last 3000 frames, so the frames of each dot are copied here when the dot ends.
That allows:
  * the first calibration (fit on the calibration dots, accuracy on the held-out check dots, then a refit
    on all of them, exactly as GazeEngine.fit/evaluate do), and
  * a quick recheck later (F3): 5 new dots are first used to measure the current accuracy (they were not
    fitted, so this shows any drift), then added to the pool and the calibration is refitted on everything.
    In the offline test on the 11 study participants (tools/live_protocol_test.py), refitting with new
    points was the only drift correction that did not make accuracy worse; a one-point shift did.

GazeEngine is used unchanged: its dot_samples() cuts the frames, its calib / eye_scale / smoother are set
the same way its own fit() sets them.
"""
from __future__ import annotations

import numpy as np

from gazecore.sessioncal import ModelCalibration

from .engine import _Setup


class CalibrationPool:
    def __init__(self, engine):
        self.e = engine
        self.points: list[dict] = []          # {dot, phase, F, eye (camera cm, unscaled), tgt (screen cm)}

    def clear(self):
        self.points.clear()

    def collect(self, dot: dict) -> int:
        """Copy the usable frames of one finished dot; returns how many there were."""
        data = self.e.dot_samples([dot])
        if data is None:
            return 0
        F, eye, tgt, _ = data
        self.points = [p for p in self.points if p["dot"] != dot["dot"]]
        self.points.append({"dot": dot["dot"], "phase": dot["phase"], "F": F, "eye": eye, "tgt": tgt})
        return len(F)

    def _arrays(self, phases):
        pts = [p for p in self.points if p["phase"] in phases]
        if not pts:
            return None
        F = np.concatenate([p["F"] for p in pts])
        eye = np.concatenate([p["eye"] for p in pts])
        tgt = np.concatenate([p["tgt"] for p in pts])
        grp = np.concatenate([np.full(len(p["F"]), i) for i, p in enumerate(pts)])
        return F, eye, tgt, grp

    def fit(self, phases, set_scale: bool) -> dict:
        data = self._arrays(phases)
        if data is None:
            return {"ok": False, "reason": "no usable frames in the dot windows (is the face visible?)"}
        F, eye, tgt, grp = data
        n_dots = len(np.unique(grp))
        if n_dots < 5:
            return {"ok": False, "reason": f"only {n_dots} dots had usable frames (need at least 5)"}
        if set_scale:                        # as GazeEngine.fit: median eye distance = measured distance
            med_z = float(np.nanmedian(eye[:, 2]))
            self.e.eye_scale = self.e.distance_cm / med_z if med_z > 0 else 1.0
        try:
            cal = ModelCalibration(_Setup(self.e.screen), self.e.key).fit(F, eye * self.e.eye_scale, tgt, grp, np.ones(len(F), bool))
        except ValueError as err:
            return {"ok": False, "reason": str(err)}
        self.e.calib = cal
        self.e.smoother.reset()
        return {"ok": True, "n_dots": int(n_dots), "n_frames": int(len(F)), "frames_per_dot": round(len(F) / n_dots, 1)}

    def evaluate(self, phases) -> dict:
        """Accuracy of the current calibration on points of these phases (as GazeEngine.evaluate)."""
        data = self._arrays(phases)
        if data is None or self.e.calib is None:
            return {"ok": False}
        F, eye, tgt, grp = data
        eye = eye * self.e.eye_scale
        P = self.e.calib.predict(F, eye)
        errs_deg, errs_cm = [], []
        for g in np.unique(grp):
            m = (grp == g) & np.isfinite(P).all(1)
            if m.sum() < 3:
                continue
            p, t, e = P[m].mean(0), tgt[m][0], eye[m].mean(0)
            errs_deg.append(float(self.e.screen.visual_angle_deg(e, p, t)[0]))
            errs_cm.append(float(np.hypot(*(p - t))))
        if not errs_deg:
            return {"ok": False}
        return {"ok": True, "acc_deg": float(np.mean(errs_deg)), "acc_cm": float(np.mean(errs_cm)), "n_dots": len(errs_deg)}
