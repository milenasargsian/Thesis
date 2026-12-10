"""Standard eye-tracking quality measures, all expressed as visual angle in degrees.

accuracy   angle at the eye between the average estimate for a dot and the dot itself
precision  RMS-S2S: root mean square of the angle between successive samples (jitter)
           SD:      root mean square angle of the samples around their own average
bias       average offset (estimate - target) in cm; drift shows up as bias changing over time
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from .geometry import Screen


def dot_metrics(pred_cm: np.ndarray, target_cm: np.ndarray, eye_cm: np.ndarray, screen: Screen) -> dict:
    ok = np.isfinite(pred_cm).all(1)
    n_all = len(pred_cm)
    if not ok.any():
        return {"n": 0, "availability": 0.0 if n_all else np.nan}
    p = pred_cm[ok]
    eye = np.nanmean(eye_cm, axis=0) if np.isfinite(eye_cm).any() else np.array([0, 0, 60.0])
    m = p.mean(0)
    t = np.asarray(target_cm, float)[None]
    err_deg = float(screen.visual_angle_deg(eye, m[None], t)[0])
    s2s = float(np.sqrt(np.mean(screen.visual_angle_deg(eye, p[1:], p[:-1]) ** 2))) if len(p) > 1 else np.nan
    sd = float(np.sqrt(np.mean(screen.visual_angle_deg(eye, p, np.repeat(m[None], len(p), 0)) ** 2)))
    return {"n": int(ok.sum()), "availability": float(ok.mean()), "pred_x": m[0], "pred_y": m[1],
            "err_cm": float(np.hypot(*(m - t[0]))), "err_deg": err_deg, "s2s_deg": s2s, "sd_deg": sd,
            "bias_x_cm": float(m[0] - t[0, 0]), "bias_y_cm": float(m[1] - t[0, 1])}


def drift(minutes: np.ndarray, err_deg: np.ndarray) -> dict:
    """Linear trend of error over time since calibration (degrees per minute)."""
    ok = np.isfinite(minutes) & np.isfinite(err_deg)
    if ok.sum() < 3 or np.ptp(minutes[ok]) == 0:
        return {"slope_deg_per_min": np.nan, "intercept_deg": np.nan, "r": np.nan, "p": np.nan}
    r = stats.linregress(minutes[ok], err_deg[ok])
    return {"slope_deg_per_min": float(r.slope), "intercept_deg": float(r.intercept), "r": float(r.rvalue), "p": float(r.pvalue)}
