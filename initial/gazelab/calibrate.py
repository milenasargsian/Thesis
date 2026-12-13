"""Calibration: model features -> screen position in cm.

Three calibrators share one interface, ``fit(F, Y, ctx=None)`` / ``predict(F, ctx=None)``:

* ``RidgeCalibrator``      angles -> screen by (polynomial) ridge regression. Baseline. Ignores head position,
                           so it breaks when the head moves after calibration.
* ``GeometricCalibrator``  head-pose-aware. Intersects the gaze ray (angles) that starts at the measured
                           head position with the screen plane, then learns only a small per-axis scale and
                           offset (regularised toward a physical prior). Because the head position enters
                           the geometry, moving the head does not break the mapping, and 1-3 calibration
                           dots are enough instead of 9-16.
* ``IdentityCalibrator`` / ``EyeTraxCalibrator`` for models that output screen positions themselves.

ctx columns (see data.CTX_COLS): head_rx, head_ry, head_rz, head_x_cm, head_y_cm, head_z_cm, brightness;
head position is in the camera frame (x right, y down, z forward), in cm.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures

HEAD = slice(3, 6)
MIN_HEAD_Z_CM = 10.0          # head distances below this are face-pipeline failures


class RidgeCalibrator:
    """Standardise -> (optional) polynomial -> ridge regression to (x_cm, y_cm).

    degree=None picks affine (1) below 9 distinct calibration targets and quadratic (2) from 9 on.
    """

    needs_ctx = False
    min_points = 3

    def __init__(self, degree: int | None = None, alpha: float = 1e-2):
        self.degree, self.alpha = degree, alpha

    def fit(self, F, Y, ctx=None) -> "RidgeCalibrator":
        F, Y = np.asarray(F, float), np.asarray(Y, float)
        ok = np.isfinite(F).all(1) & np.isfinite(Y).all(1)
        F, Y = F[ok], Y[ok]
        n_targets = len(np.unique(np.round(Y, 3), axis=0))
        if n_targets < self.min_points:
            raise ValueError(f"need >= {self.min_points} distinct calibration targets, got {n_targets}")
        deg = self.degree or (2 if n_targets >= 9 and F.shape[1] <= 3 else 1)
        self.mu, self.sd = F.mean(0), F.std(0) + 1e-9
        self.poly = PolynomialFeatures(deg, include_bias=False)
        self.reg = Ridge(alpha=self.alpha).fit(self.poly.fit_transform((F - self.mu) / self.sd), Y)
        return self

    def predict(self, F, ctx=None) -> np.ndarray:
        F = np.asarray(F, float)
        out = np.full((len(F), 2), np.nan)
        ok = np.isfinite(F).all(1)
        if ok.any():
            out[ok] = self.reg.predict(self.poly.transform((F[ok] - self.mu) / self.sd))
        return out


class GeometricCalibrator:
    """Head-pose-aware, few-shot calibrator.

    With the gaze direction (pitch/yaw), and the head position (hx, hy, hz) in the camera frame, the point where
    the gaze ray from the head meets the screen plane is

        gx = hx + sx * hz * tan(a_h)                      a_h = horizontal gaze angle
        gy = hy + sy * hz * tan(a_v) / cos(a_h)           a_v = vertical gaze angle

    Models differ in sign conventions, in units (radians/degrees) and L2CS-Net even swaps the names of the two
    angles. So the (swap, sx, sy) configuration comes from a per-model `hint` and is overridden by the data only if
    another configuration fits clearly better (< 60 % of the hint's objective); units are detected automatically.
    The screen position is then a per-axis affine map of (gx, gy):

        X = ax * gx + bx,   Y = ay * gy + by

    fitted with a prior pulling the scale toward `prior_scale` (1.0 = the geometry is metric). The prior is worth
    `prior_points` calibration targets: with 1-2 dots the scale stays physical and the offset comes from the data,
    with 9 dots the data dominate. Fits are Huber-reweighted (robust to bad frames) from 4 targets on, and from 9
    targets a small ridge-regularised quadratic residual model is added.
    """

    needs_ctx = True
    min_points = 1
    CONFIGS = [(sw, sx, sy) for sw in (False, True) for sx in (-1, 1) for sy in (-1, 1)]

    def __init__(self, hint=(False, -1, -1), prior_points: float = 1.0, prior_scale=1.0, robust: bool = True,
                 refine: bool = True, refine_alpha: float = 3.0, screen_cm=(34.5, 19.4)):
        self.hint = tuple(hint)
        self.prior_points = prior_points
        # variance of g over a full-screen sweep: the absolute reference that sets how strong the scale prior is,
        # so the prior still holds when the calibration data carry (almost) no scale information (1 dot)
        self.ref_var = np.array([screen_cm[0] ** 2 / 12, screen_cm[1] ** 2 / 12])
        self.prior = np.broadcast_to(np.asarray(prior_scale, float), (2,)).copy()   # (ax0, ay0); population estimate if known
        self.robust, self.refine, self.refine_alpha = robust, refine, refine_alpha
        self.cfg = self.hint
        self.deg = False
        self.coef = np.array([[self.prior[0], 0.0], [self.prior[1], 0.0]])    # per axis (a, b)
        self.res = None

    # -- geometry
    def _valid(self, F, ctx) -> np.ndarray:
        return (np.isfinite(F[:, :2]).all(1) & np.isfinite(ctx[:, HEAD]).all(1) & (ctx[:, 5] > MIN_HEAD_Z_CM))

    def _geo(self, F, ctx, cfg) -> tuple[np.ndarray, np.ndarray]:
        swap, sx, sy = cfg
        ang = np.clip(np.radians(F[:, :2]) if self.deg else F[:, :2], -1.2, 1.2)
        pitch, yaw = ang[:, 0], ang[:, 1]
        a_h, a_v = (pitch, yaw) if swap else (yaw, pitch)
        hx, hy, hz = ctx[:, 3], ctx[:, 4], ctx[:, 5]
        return hx + sx * hz * np.tan(a_h), hy + sy * hz * np.tan(a_v) / np.cos(a_h)

    def _fit_axis(self, g, y, w, n_targets, a0, ref_var):
        sw = w.sum()
        gm, ym = (w * g).sum() / sw, (w * y).sum() / sw
        gc = g - gm
        sgg, sgy = (w * gc * gc).sum(), (w * gc * (y - ym)).sum()
        prior_w = self.prior_points * (sw / max(n_targets, 1)) * ref_var     # worth `prior_points` full-sweep targets
        a = a0 if sgg < 1e-9 else (sgy + prior_w * a0) / (sgg + prior_w)
        b = ym - a * gm
        obj = (w * (a * g + b - y) ** 2).sum() + prior_w * (a - a0) ** 2
        return a, b, obj

    def _base(self, F, ctx) -> np.ndarray:
        gx, gy = self._geo(F, ctx, self.cfg)
        return np.column_stack([self.coef[0, 0] * gx + self.coef[0, 1], self.coef[1, 0] * gy + self.coef[1, 1]])

    # -- API
    def fit(self, F, Y, ctx=None) -> "GeometricCalibrator":
        if ctx is None:
            raise ValueError("GeometricCalibrator needs the head position (ctx)")
        F, Y, ctx = np.asarray(F, float), np.asarray(Y, float), np.asarray(ctx, float)
        ok = self._valid(F, ctx) & np.isfinite(Y).all(1)
        if not ok.any():
            raise ValueError("no frames with gaze and head position")
        F, Y, ctx = F[ok], Y[ok], ctx[ok]
        n_targets = len(np.unique(np.round(Y, 3), axis=0))
        self.deg = bool(np.nanmax(np.abs(F[:, :2])) > 3.2)            # radians stay well below pi
        w = np.ones(len(F))
        fits = {}
        for cfg in self.CONFIGS:                                       # pick the sign/axis convention
            gx, gy = self._geo(F, ctx, cfg)
            fx, fy = self._fit_axis(gx, Y[:, 0], w, n_targets, self.prior[0], self.ref_var[0]), self._fit_axis(gy, Y[:, 1], w, n_targets, self.prior[1], self.ref_var[1])
            fits[cfg] = (fx[2] + fy[2], fx[:2], fy[:2])
        other = min((c for c in self.CONFIGS if c != self.hint), key=lambda c: fits[c][0])
        self.cfg = other if fits[other][0] < 0.6 * fits[self.hint][0] else self.hint
        self.coef = np.array([fits[self.cfg][1], fits[self.cfg][2]], float)
        if self.robust and n_targets >= 4:                             # Huber IRLS: ignore bad frames
            gx, gy = self._geo(F, ctx, self.cfg)
            for _ in range(4):
                r = np.linalg.norm(self._base(F, ctx) - Y, axis=1)
                k = max(2.0, 2.5 * float(np.median(r)))
                w = np.minimum(1.0, k / np.maximum(r, 1e-9))
                self.coef[0] = self._fit_axis(gx, Y[:, 0], w, n_targets, self.prior[0], self.ref_var[0])[:2]
                self.coef[1] = self._fit_axis(gy, Y[:, 1], w, n_targets, self.prior[1], self.ref_var[1])[:2]
        self.res = None
        if self.refine and n_targets >= 9:                             # small non-linear correction
            base = self._base(F, ctx)
            self._r_mu, self._r_sd = base.mean(0), base.std(0) + 1e-9
            self._poly = PolynomialFeatures(2, include_bias=False)
            self.res = Ridge(alpha=self.refine_alpha).fit(self._poly.fit_transform((base - self._r_mu) / self._r_sd), Y - base,
                                                          sample_weight=w)
        return self

    def predict(self, F, ctx=None) -> np.ndarray:
        if ctx is None:
            raise ValueError("GeometricCalibrator needs the head position (ctx)")
        F, ctx = np.asarray(F, float), np.asarray(ctx, float)
        out = np.full((len(F), 2), np.nan)
        ok = self._valid(F, ctx)
        if ok.any():
            base = self._base(F[ok], ctx[ok])
            if self.res is not None:
                base = base + self.res.predict(self._poly.transform((base - self._r_mu) / self._r_sd))
            out[ok] = base
        return out

    def describe(self) -> str:
        return (f"cfg(swap,sx,sy)={self.cfg} deg={self.deg} scale=({self.coef[0, 0]:.2f}, {self.coef[1, 0]:.2f}) "
                f"offset=({self.coef[0, 1]:.1f}, {self.coef[1, 1]:.1f}) cm")


class IdentityCalibrator:
    """For models that already output a screen position (WebGazer: calibrated inside the browser)."""

    needs_ctx = False
    min_points = 0

    def fit(self, F, Y, ctx=None):
        return self

    def predict(self, F, ctx=None) -> np.ndarray:
        return np.asarray(F, float)[:, :2].copy()


class EyeTraxCalibrator:
    """EyeTrax's own regression head (ridge by default) trained on its landmark features."""

    needs_ctx = False
    min_points = 3

    def __init__(self, kind: str = "ridge"):
        self.kind = kind

    def fit(self, F, Y, ctx=None):
        from eyetrax.models import create_model  # imported lazily: heavy deps

        F, Y = np.asarray(F, float), np.asarray(Y, float)
        ok = np.isfinite(F).all(1) & np.isfinite(Y).all(1)
        if len(np.unique(np.round(Y[ok], 3), axis=0)) < self.min_points:
            raise ValueError("EyeTrax needs >= 3 distinct calibration targets")
        self.model = create_model(self.kind)
        self.model.train(F[ok], Y[ok])
        return self

    def predict(self, F, ctx=None):
        F = np.asarray(F, float)
        out = np.full((len(F), 2), np.nan)
        ok = np.isfinite(F).all(1)
        if ok.any():
            out[ok] = self.model.predict(F[ok])
        return out


def cv_predict(make_cal, F: np.ndarray, Y: np.ndarray, groups: np.ndarray, ctx: np.ndarray | None = None) -> np.ndarray:
    """Leave-one-group-out predictions (groups = calibration grid point), i.e. error on a screen location the
    calibrator has not seen. Used to weight models without touching test data."""
    out = np.full((len(F), 2), np.nan)
    for g in np.unique(groups):
        tr, te = groups != g, groups == g
        try:
            cal = make_cal().fit(F[tr], Y[tr], None if ctx is None else ctx[tr])
            out[te] = cal.predict(F[te], None if ctx is None else ctx[te])
        except ValueError:
            pass
    return out
