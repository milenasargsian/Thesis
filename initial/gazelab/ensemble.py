"""Ways of combining several calibrated models.

All methods work on *screen positions in cm* (after the shared calibration), never on raw
angles: raw angles from different models can have different units and sign conventions,
screen positions cannot.

P has shape (M, N, 2): M models, N samples, (x, y); NaN means the model had no output.
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.linear_model import RidgeCV


def combine_mean(P: np.ndarray) -> np.ndarray:
    """Simple average over the models that produced an output."""
    with np.errstate(all="ignore"):
        return np.nanmean(P, axis=0)


def combine_weighted(P: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted average; weights are renormalised per sample over the available models."""
    w = np.asarray(w, float)[:, None, None] * np.isfinite(P)
    num = np.nansum(np.where(np.isfinite(P), P, 0) * w, axis=0)
    den = w.sum(0)
    with np.errstate(all="ignore"):
        return np.where(den > 0, num / den, np.nan)


def combine_robust(P: np.ndarray, w: np.ndarray, k: float = 2.5, min_abs_cm: float = 3.0) -> np.ndarray:
    """Weighted average after rejecting models that disagree with the others (a failing landmark detector,
    a blink, a model that breaks under glasses). A model is dropped at a sample when it is farther than
    max(min_abs_cm, k * median distance) from the per-axis median of all models; with fewer than 3 models
    available at a sample nothing is rejected."""
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)                # all-NaN samples are expected (no model output)
        med = np.nanmedian(P, axis=0)                                  # (N,2)
        dist = np.linalg.norm(P - med[None], axis=2)                   # (M,N)
        thr = np.maximum(min_abs_cm, k * np.nanmedian(dist, axis=0))   # (N,)
    keep = (dist <= thr[None]) | (np.isfinite(P).all(2).sum(0) < 3)[None]
    out = combine_weighted(np.where(keep[..., None], P, np.nan), w)
    return np.where(np.isfinite(out).all(1, keepdims=True), out, combine_weighted(P, w))


def inverse_error_weights(err: np.ndarray, power: float = 2.0) -> np.ndarray:
    """w_m ~ 1 / err_m^power, NaN/inf errors get weight 0. err is e.g. the calibration CV RMSE."""
    err = np.asarray(err, float)
    w = np.where(np.isfinite(err) & (err > 0), 1.0 / np.maximum(err, 1e-6) ** power, 0.0)
    return w / w.sum() if w.sum() > 0 else np.full_like(w, 1.0 / len(w))


class Stacker:
    """Condition-aware stacking.

    Learns a correction on top of the plain mean:
        target - mean(P)  ~  ridge( [P_m - mean(P) for every model m] + context )
    where context = head pose, head distance and image brightness. The model can therefore
    learn e.g. "when the head is turned, trust model A less". Train it on *other*
    sessions/participants than the ones it is tested on.
    """

    def __init__(self, alphas=(0.1, 1, 10, 100, 1000)):
        self.alphas = alphas

    @staticmethod
    def design(P: np.ndarray, ctx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        base = combine_mean(P)                                    # (N, 2)
        dev = np.where(np.isfinite(P), P - base[None], 0.0)       # missing model -> no deviation
        X = np.concatenate([dev.transpose(1, 0, 2).reshape(P.shape[1], -1), np.nan_to_num(ctx)], axis=1)
        return X, base

    def fit(self, P: np.ndarray, ctx: np.ndarray, Y: np.ndarray) -> "Stacker":
        X, base = self.design(P, ctx)
        ok = np.isfinite(base).all(1) & np.isfinite(Y).all(1)
        self.mu, self.sd = X[ok].mean(0), X[ok].std(0) + 1e-9
        self.reg = RidgeCV(alphas=self.alphas).fit((X[ok] - self.mu) / self.sd, Y[ok] - base[ok])
        return self

    def predict(self, P: np.ndarray, ctx: np.ndarray) -> np.ndarray:
        X, base = self.design(P, ctx)
        return base + self.reg.predict((X - self.mu) / self.sd)
