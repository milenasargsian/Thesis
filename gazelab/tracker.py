"""GazeTracker: the full real-time chain, independent of camera and display.

    per frame:   model features + head context
                 -> calibrated positions of every model (head-pose aware)
                 -> robust combination (outlier models rejected)
                 -> online correction (implicit calibration from clicks, drift tracking)
                 -> stabiliser (blink hold, spike gate, One-Euro, fixation snapping)
    per click:   tracker.feedback(click position) keeps the calibration alive without recalibration
    always:      posture monitor tells the app when the user has moved so far that a quick re-check is advisable
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .adapt import OnlineAdapter, PostureMonitor
from .combined import CombinedGaze
from .filters import GazeStabilizer


@dataclass
class TrackResult:
    t: float
    per_model: dict = field(default_factory=dict)
    raw: np.ndarray | None = None          # combined point before any correction
    adapted: np.ndarray | None = None      # after the online (drift) correction
    out: np.ndarray | None = None          # final, stabilised point
    posture: dict = field(default_factory=dict)
    bias: np.ndarray = field(default_factory=lambda: np.zeros(2))


class GazeTracker:
    def __init__(self, models: list[str], kind: str = "geometric", combine: str = "robust", adapt: str = "bias",
                 stabilize: bool = True, screen_cm=(34.5, 19.4), prior_scales: dict | None = None,
                 adapter_kw: dict | None = None, stabilizer_kw: dict | None = None, posture_kw: dict | None = None):
        self.cg = CombinedGaze(models, combine, kind, screen_cm, prior_scales)
        self.adapter = OnlineAdapter(adapt, **(adapter_kw or {}))
        W, H = screen_cm
        self.stab = GazeStabilizer(**{"bounds": (-8.0, -8.0, W + 8.0, H + 8.0), **(stabilizer_kw or {})})
        self.posture = PostureMonitor(**(posture_kw or {}))
        self.use_stab = stabilize
        self.raw_buf: deque = deque(maxlen=64)

    def calibrate(self, feats, ctx, grid_ids, targets_cm) -> "GazeTracker":
        self.cg.fit(feats, ctx, grid_ids, targets_cm)
        self.posture.set_reference(ctx)
        self.adapter.reset(); self.stab.reset(); self.raw_buf.clear()
        return self

    def process(self, vecs: dict, ctx_vec, t: float) -> TrackResult:
        per, raw = self.cg.predict_one(vecs, ctx_vec)
        self.raw_buf.append((t, raw))
        adapted = self.adapter.correct(raw)
        out = self.stab.update(adapted, t) if self.use_stab else adapted
        post = self.posture.update(ctx_vec, t, self.adapter.residual_ema)
        return TrackResult(t, per, raw, adapted, out, post, self.adapter.bias.copy())

    def feedback(self, target_cm, t: float, window_s: float = 0.6) -> bool:
        """The user clicked at target_cm at time t (looking at it): learn from it. Returns True if it was used."""
        pts = [p for (tt, p) in self.raw_buf if p is not None and t - window_s <= tt <= t + 0.05]
        if not pts:
            return False
        return self.adapter.update(np.median(np.array(pts), axis=0), np.asarray(target_cm, float), t)
