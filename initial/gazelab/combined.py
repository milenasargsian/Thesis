"""The combined (ensemble) gaze model: calibrate every model, weight, reject outliers, combine.

Same maths as the offline evaluation, so what you measure offline is what runs live.
"""
from __future__ import annotations

import numpy as np

from .calibrate import cv_predict
from .ensemble import combine_mean, combine_robust, combine_weighted, inverse_error_weights
from .models import make_calibrator


class CombinedGaze:
    """mode: 'mean' | 'weighted' (inverse calibration-CV error) | 'robust' (weighted + per-frame outlier model rejection)."""

    def __init__(self, models: list[str], mode: str = "robust", kind: str = "geometric",
                 screen_cm=(34.5, 19.4), prior_scales: dict | None = None):
        assert mode in ("mean", "weighted", "robust")
        self.models, self.mode, self.kind, self.screen_cm = list(models), mode, kind, screen_cm
        self.prior_scales = prior_scales or {}
        self.cal: dict[str, object] = {}
        self.cv_rmse: dict[str, float] = {}
        self.weights = np.ones(len(self.models)) / max(len(self.models), 1)

    def _make(self, m: str):
        return make_calibrator(m, self.kind, self.screen_cm, self.prior_scales.get(m, 1.0))

    def fit(self, feats: dict[str, np.ndarray], ctx: np.ndarray, grid_ids: np.ndarray, targets_cm: np.ndarray) -> "CombinedGaze":
        """feats[m]: (N,d) per-frame features of the calibration clicks; ctx: (N,7); targets_cm: (N,2)."""
        for m in self.models:
            F = feats[m]
            try:
                self.cal[m] = self._make(m).fit(F, targets_cm, ctx)
            except ValueError:
                self.cal.pop(m, None)
                self.cv_rmse[m] = np.nan
                continue
            cvp = cv_predict(lambda m=m: self._make(m), F, targets_cm, grid_ids, ctx)
            e = np.linalg.norm(cvp - targets_cm, axis=1)
            self.cv_rmse[m] = float(np.sqrt(np.nanmean(e ** 2))) if np.isfinite(e).any() else np.nan
        usable = [m for m in self.models if m in self.cal]
        rm = np.array([self.cv_rmse.get(m, np.nan) for m in self.models])
        if self.mode != "mean" and usable and np.isfinite([self.cv_rmse[m] for m in usable]).all():
            self.weights = inverse_error_weights(rm)
        else:                                            # too few dots for CV (e.g. 1-3) -> equal weights
            w = np.array([1.0 if m in self.cal else 0.0 for m in self.models])
            self.weights = w / max(w.sum(), 1)
        return self

    def predict_models(self, feats: dict[str, np.ndarray], ctx: np.ndarray) -> np.ndarray:
        """feats[m]: (N,d) (rows may be NaN) -> P (M,N,2) calibrated positions in cm."""
        N = len(ctx)
        P = np.full((len(self.models), N, 2), np.nan)
        for i, m in enumerate(self.models):
            if m in self.cal and m in feats:
                P[i] = self.cal[m].predict(feats[m], ctx)
        return P

    def combine(self, P: np.ndarray) -> np.ndarray:
        if self.mode == "mean":
            return combine_mean(P)
        return combine_robust(P, self.weights) if self.mode == "robust" else combine_weighted(P, self.weights)

    def predict_one(self, vecs: dict[str, np.ndarray | None], ctx_vec):
        """One frame: vecs[m] = feature vector or None. Returns (per-model dict of (x,y)|None, combined (x,y)|None)."""
        ctx = np.asarray(ctx_vec, float)[None]
        feats = {m: (np.full((1, 2), np.nan) if vecs.get(m) is None else np.asarray(vecs[m], float)[None]) for m in self.models}
        P = self.predict_models(feats, ctx)
        comb = self.combine(P)[0]
        per = {m: (P[i, 0] if np.isfinite(P[i, 0]).all() else None) for i, m in enumerate(self.models)}
        return per, (comb if np.isfinite(comb).all() else None)

    def describe(self) -> str:
        return ", ".join(f"{m}: w={w:.2f} (cv {self.cv_rmse.get(m, np.nan):.1f} cm)" for m, w in zip(self.models, self.weights))
