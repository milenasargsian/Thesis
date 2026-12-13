"""Online adaptation: implicit calibration and drift tracking.

After the (short) calibration, every click is a free label: the user looks where they click. The adapter turns
those clicks into small corrections of the gaze point, so accuracy does not decay when the user shifts posture or
the lighting changes, and no explicit recalibration is needed.

* mode "bias":   a Kalman filter tracks a slowly drifting 2-D offset. Its uncertainty grows with time since the last
                 click, so the first click after a long pause corrects more than a click right after another one.
* mode "affine": a time-weighted ridge fit of a full affine correction (scale + offset), pulled toward the identity;
                 needs more clicks, handles scale drift.

Clicks where the gaze obviously was not on the cursor are rejected by a residual gate (but if the gate keeps
rejecting, the model has really drifted away and the adapter re-syncs).
"""
from __future__ import annotations

import numpy as np


class OnlineAdapter:
    def __init__(self, mode: str = "bias", q_per_s: float = 0.02, r_cm2: float = 2.0, p0_cm2: float = 4.0,
                 gate_cm: float = 10.0, rescue_after: int = 4, max_bias_cm: float = 10.0,
                 half_life_s: float = 120.0, ridge: float = 0.5, min_affine_samples: int = 6):
        assert mode in ("none", "bias", "affine")
        self.mode, self.q, self.r, self.p0 = mode, q_per_s, r_cm2, p0_cm2
        self.gate, self.rescue_after, self.max_bias = gate_cm, rescue_after, max_bias_cm
        self.half_life, self.ridge, self.min_aff = half_life_s, ridge, min_affine_samples
        self.reset()

    def reset(self) -> None:
        self.bias = np.zeros(2)
        self.P = np.full(2, self.p0)
        self.A = np.eye(2)
        self.b = np.zeros(2)
        self.samples: list[tuple[float, np.ndarray, np.ndarray]] = []   # (t, uncorrected pred, target)
        self.last_t: float | None = None
        self.rejected = 0
        self.n_accepted = 0
        self.residual_ema = 0.0

    # -- apply
    def correct(self, p):
        if p is None or self.mode == "none":
            return p
        p = np.asarray(p, float)
        if self.mode == "bias":
            return p + self.bias
        return p @ self.A.T + self.b

    # -- learn from a click
    def update(self, pred, target, t: float | None = None) -> bool:
        """pred = gaze estimate (uncorrected) around the click, target = click position. Returns True if used."""
        if self.mode == "none" or pred is None:
            return False
        pred, target = np.asarray(pred, float), np.asarray(target, float)
        if not (np.isfinite(pred).all() and np.isfinite(target).all()):
            return False
        t = (self.last_t + 1.0 if self.last_t is not None else 0.0) if t is None else t
        resid = float(np.linalg.norm(target - self.correct(pred)))
        if resid > self.gate:
            self.rejected += 1
            if self.rejected < self.rescue_after:
                return False
            self.P[:] = self.p0                                    # persistent disagreement: the model really drifted
        self.rejected = 0
        self.residual_ema = resid if self.n_accepted == 0 else 0.7 * self.residual_ema + 0.3 * resid
        dt = 1.0 if self.last_t is None else max(t - self.last_t, 0.0)
        if self.mode == "bias":
            self.P = self.P + self.q * dt                          # drift uncertainty grows with time
            K = self.P / (self.P + self.r)
            self.bias = np.clip(self.bias + K * ((target - pred) - self.bias), -self.max_bias, self.max_bias)
            self.P = (1 - K) * self.P
        else:
            self.samples.append((t, pred.copy(), target.copy()))
            self._fit_affine(t)
        self.last_t = t
        self.n_accepted += 1
        return True

    def _fit_affine(self, now: float) -> None:
        if len(self.samples) < self.min_aff:                       # too few clicks for scale: offset only
            ts, P, T = (np.array(x) for x in zip(*self.samples))
            w = 0.5 ** ((now - ts) / self.half_life)
            self.A, self.b = np.eye(2), (w[:, None] * (T - P)).sum(0) / w.sum()
            return
        ts, P, T = (np.array(x) for x in zip(*self.samples))
        w = 0.5 ** ((now - ts) / self.half_life)
        Phi = np.column_stack([P, np.ones(len(P))])                # delta = target - pred  ~  C p + b
        reg = np.diag([self.ridge * w.sum() * 100, self.ridge * w.sum() * 100, 1e-9])
        sol = np.linalg.solve(Phi.T @ (w[:, None] * Phi) + reg, Phi.T @ (w[:, None] * (T - P)))
        self.A, self.b = np.eye(2) + sol[:2].T, sol[2]


class PostureMonitor:
    """Detects that the user has moved away from the calibration posture (head position/rotation), and suggests
    a quick re-check when that coincides with growing residuals of the implicit calibration."""

    def __init__(self, dist_cm: float = 6.0, rot_deg: float = 15.0, hold_s: float = 3.0, residual_cm: float = 3.5):
        self.dist_cm, self.rot_deg, self.hold_s, self.residual_cm = dist_cm, rot_deg, hold_s, residual_cm
        self.ref = None
        self._since: float | None = None
        self._away = False

    def set_reference(self, ctx_rows: np.ndarray) -> None:
        rows = np.asarray(ctx_rows, float)
        rows = rows[np.isfinite(rows[:, :6]).all(1)]
        self.ref = np.median(rows[:, :6], axis=0) if len(rows) else None

    def deviation(self, ctx) -> tuple[float, float]:
        if self.ref is None or ctx is None or not np.isfinite(np.asarray(ctx)[:6]).all():
            return float("nan"), float("nan")
        c = np.asarray(ctx, float)
        return float(np.linalg.norm(c[3:6] - self.ref[3:6])), float(np.degrees(np.linalg.norm(c[:3] - self.ref[:3])))

    def update(self, ctx, t: float, residual_ema: float = 0.0) -> dict:
        d_cm, d_deg = self.deviation(ctx)
        if np.isfinite(d_cm):                          # hysteresis: enter at the threshold, leave below 75 % of it
            k = 0.75 if self._away else 1.0
            self._away = bool(d_cm > k * self.dist_cm or d_deg > k * self.rot_deg)
        away = self._away
        self._since = (t if self._since is None else self._since) if away else None
        moved = away and (t - self._since) >= self.hold_s
        return {"dev_cm": d_cm, "dev_deg": d_deg, "moved": bool(moved),
                "recalibrate": bool(moved and residual_ema > self.residual_cm) or residual_ema > 2 * self.residual_cm}
