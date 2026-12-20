"""From each model's raw output to a point on the screen, the same way for all six models.

1. Per model kind
   angles   : AngleCorrector (default). The model's gaze angles get a small personal correction
              (offset, plus scale/rotation if the data support it), fitted against the TRUE angles from
              the eye to each calibration dot. The corrected gaze ray is then intersected with the
              screen using the eye position of that frame. Head movement is handled by the geometry,
              not learned, so it keeps working when the person moves after calibration.
              (ScreenMapper on [screen x, screen y, pitch, yaw] is kept as the "regression" option for
              comparison: it learns from gaze point and angles together, which agree while the head is
              still during calibration, and fails when the head moves afterwards.)
   screen   : WebEyeTrack's own screen point -> degree-2 polynomial ridge (corrects scale/offset).
   features : EyeTrax (486 numbers) -> linear ridge; GazeTracking (6 numbers) -> degree-2 ridge.
2. The ridge strength is chosen by leave-one-dot-out cross-validation on the calibration dots.
   That cross-validated error ("CV error") is also what ranks the models for fusion, so the test
   dots are never used to choose anything.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from .geometry import Screen, angles_to_vector, fit_convention, vector_to_angles

ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
# For AngleCorrector: small alpha = full 2x2 correction, the largest = offset only.
ANGLE_ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0, 1e5)


def model_inputs(kind: str, F: np.ndarray, eye_cm: np.ndarray, screen: Screen, conv=None) -> np.ndarray:
    """Turn raw features (N,d) into calibration inputs. NaN rows stay NaN."""
    F = np.asarray(F, float)
    if kind == "angles":
        vec = angles_to_vector(F, conv)
        hit = screen.intersect(eye_cm, vec)
        return np.column_stack([hit, F])
    return F


def _pipe(kind: str, dim: int, alpha: float):
    steps = [StandardScaler()]
    if kind != "angles" and dim <= 8:
        steps += [PolynomialFeatures(2, include_bias=False), StandardScaler()]
    return make_pipeline(*steps, Ridge(alpha=alpha))


class ScreenMapper:
    """Calibration inputs -> screen (x, y) in cm."""

    def __init__(self, kind: str):
        self.kind = kind

    def fit(self, X: np.ndarray, Y: np.ndarray, groups: np.ndarray):
        ok = np.isfinite(X).all(1)
        X, Y, groups = X[ok], Y[ok], groups[ok]
        dots = np.unique(groups)
        if len(dots) < 4:
            raise ValueError(f"only {len(dots)} calibration dots with data (need >= 4)")
        best = None
        for a in ALPHAS:
            errs = []
            for g in dots:                       # leave one calibration dot out
                tr, te = groups != g, groups == g
                p = _pipe(self.kind, X.shape[1], a).fit(X[tr], Y[tr]).predict(X[te])
                errs.append(np.hypot(*(p.mean(0) - Y[te][0])))
            e = float(np.mean(errs))
            if best is None or e < best[0]:
                best = (e, a)
        self.cv_error_cm, self.alpha = best
        self.n_dots = len(dots)
        self.model = _pipe(self.kind, X.shape[1], self.alpha).fit(X, Y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(X)
        out = np.full((len(X), 2), np.nan)
        ok = np.isfinite(X).all(1)
        if ok.any():
            out[ok] = self.model.predict(X[ok])
        return out


def common_angles(F: np.ndarray, conv) -> np.ndarray:
    """Model angles in the model's own convention -> (pitch, yaw) in the ptgaze convention."""
    return vector_to_angles(angles_to_vector(np.asarray(F, float), conv))


class AngleCorrector:
    """Angle models: personal correction of the gaze angles, then gaze ray -> screen.

    corrected = angles + W @ angles + c, fitted on calibration frames against the true eye -> dot
    angles. Ridge shrinks W towards 0, so with little evidence it becomes an offset-only correction.
    """

    kind = "angles"

    def __init__(self, screen: Screen, conv):
        self.screen, self.conv = screen, conv

    def _ok(self, A, eye):
        return np.isfinite(A).all(1) & np.isfinite(eye).all(1)

    def _screen(self, model, A, eye):
        C = A + model.predict(A)
        return self.screen.intersect(eye, angles_to_vector(C))

    def fit(self, F: np.ndarray, eye: np.ndarray, target: np.ndarray, groups: np.ndarray):
        A = common_angles(F, self.conv)
        T = vector_to_angles(self.screen.true_gaze(eye, target))
        ok = self._ok(A, eye) & np.isfinite(T).all(1)
        A, T, eye, target, groups = A[ok], T[ok], eye[ok], target[ok], groups[ok]
        dots = np.unique(groups)
        if len(dots) < 4:
            raise ValueError(f"only {len(dots)} calibration dots with data (need >= 4)")
        best = None
        for a in ANGLE_ALPHAS:
            errs = []
            for g in dots:                       # leave one calibration dot out
                tr, te = groups != g, groups == g
                m = Ridge(alpha=a).fit(A[tr], T[tr] - A[tr])
                p = self._screen(m, A[te], eye[te])
                errs.append(np.hypot(*(np.nanmean(p, 0) - target[te][0])))
            e = float(np.nanmean(errs))
            if best is None or e < best[0]:
                best = (e, a)
        self.cv_error_cm, self.alpha = best
        self.n_dots = len(dots)
        self.model = Ridge(alpha=self.alpha).fit(A, T - A)
        return self

    def predict(self, F: np.ndarray, eye: np.ndarray) -> np.ndarray:
        A = common_angles(F, self.conv)
        out = np.full((len(A), 2), np.nan)
        ok = self._ok(A, eye)
        if ok.any():
            out[ok] = self._screen(self.model, A[ok], eye[ok])
        return out


# ------------------------------------------------------------------ "raw" (uncalibrated) outputs
def fit_screen_signs(npog: np.ndarray, target_cm: np.ndarray, screen: Screen):
    """WebEyeTrack's normalised point -> screen cm without calibration: only the sign of each axis is
    chosen (on calibration dots). Returns ((sx, sy), function)."""
    ok = np.isfinite(npog).all(1)

    def to_cm(p, s):
        return np.column_stack([(0.5 + s[0] * p[:, 0]) * screen.w_cm, (0.5 + s[1] * p[:, 1]) * screen.h_cm])

    signs = [(a, b) for a in (-1, 1) for b in (-1, 1)]
    best = min(signs, key=lambda s: np.median(np.hypot(*(to_cm(npog[ok], s) - target_cm[ok]).T))) if ok.any() else (1, 1)
    return best, (lambda p: to_cm(np.atleast_2d(p), best))


__all__ = ["AngleCorrector", "ScreenMapper", "model_inputs", "fit_convention", "fit_screen_signs", "ALPHAS"]
