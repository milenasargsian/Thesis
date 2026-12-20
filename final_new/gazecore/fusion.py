"""Combining the best models (the "fusion" of H5).

All methods work on calibrated screen predictions (cm) of the top-k models for the same frame:

    plain average     mean of the available models
    inverse-error     weights 1 / CV-error^2 from the participant's own calibration dots
    fusion network    small neural network (MLP) that learns a correction on top of the
                      inverse-error average from: each model's prediction, how much the models
                      disagree, eye position, head rotation and brightness. It is trained on OTHER
                      participants only (leave-one-participant-out), so it cannot memorise people.
    oracle            for each dot, the single model that happened to be best: an upper bound
                      showing how much any fusion could gain (not a usable method).
"""
from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CTX = ["eye_x_cm", "eye_y_cm", "eye_z_cm", "head_rx", "head_ry", "head_rz", "brightness"]


def wide_frames(pred: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """Long per-frame predictions -> one row per (participant, frame) with px_<m>, py_<m> columns."""
    keys = ["participant", "frame", "dot_id", "phase", "tx", "ty", *CTX]
    p = pred[pred.model.isin(models)]
    w = p.pivot_table(index=["participant", "frame"], columns="model", values=["px", "py"])
    w.columns = [f"{a}_{b}" for a, b in w.columns]
    base = p.drop_duplicates(["participant", "frame"])[keys].set_index(["participant", "frame"])
    return base.join(w, how="inner").reset_index()


def weighted(w: pd.DataFrame, models: list[str], weights: dict | None) -> np.ndarray:
    """Weighted mean over the models that produced output for each frame."""
    P = np.stack([w[[f"px_{m}", f"py_{m}"]].to_numpy(float) for m in models], 1)        # (N, k, 2)
    wt = np.array([1.0 if weights is None else weights.get(m, 0.0) for m in models])[None, :].repeat(len(w), 0)
    ok = np.isfinite(P).all(2)
    wt = np.where(ok, wt, 0.0)
    s = wt.sum(1, keepdims=True)
    out = np.nansum(np.nan_to_num(P) * wt[..., None], 1) / np.where(s > 0, s, np.nan)
    return out


def disagreement_cm(w: pd.DataFrame, models: list[str]) -> np.ndarray:
    """Mean pairwise distance between the models' predictions (cm)."""
    d = [np.hypot(w[f"px_{a}"] - w[f"px_{b}"], w[f"py_{a}"] - w[f"py_{b}"]) for a, b in itertools.combinations(models, 2)]
    if not d:
        return np.full(len(w), np.nan)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # frames where no pair is available
        return np.nanmean(np.vstack(d), 0)


def _net_inputs(w: pd.DataFrame, models: list[str], base: np.ndarray) -> np.ndarray:
    cols = [w[f"{a}_{m}"].to_numpy(float) - base[:, i] for m in models for i, a in enumerate(("px", "py"))]
    return np.column_stack([*cols, base, disagreement_cm(w, models), w[CTX].to_numpy(float)])


class FusionNet:
    """MLP that predicts a correction (target - inverse-error average)."""

    def __init__(self, models: list[str], seed: int = 17):
        self.models = models
        self.net = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3,
                                                                early_stopping=True, max_iter=500, random_state=seed))

    def fit(self, w: pd.DataFrame, base: np.ndarray):
        X = _net_inputs(w, self.models, base)
        Y = w[["tx", "ty"]].to_numpy(float) - base
        ok = np.isfinite(X).all(1) & np.isfinite(Y).all(1)
        if ok.sum() < 50:
            raise ValueError("too little training data for the fusion network")
        self.net.fit(X[ok], Y[ok])
        return self

    def predict(self, w: pd.DataFrame, base: np.ndarray) -> np.ndarray:
        X = _net_inputs(w, self.models, base)
        out = base.copy()                       # frames with a missing input fall back to the base
        ok = np.isfinite(X).all(1)
        if ok.any():
            out[ok] = base[ok] + self.net.predict(X[ok])
        return out
