"""Coordinate systems and angle maths.

Screen (what the participant sees): centimetres, origin at the top-left corner of the screen,
x to the right, y down.

Camera (OpenCV convention): centimetres, origin at the webcam, x to the camera's right (= the
participant's LEFT, because the camera faces the participant), y down, z away from the camera
towards the participant. The webcam sits centred above the screen, `cam_above_cm` above the top
edge of the visible screen area, and the screen is treated as the plane z = 0.

Gaze vectors point from the eyes towards where the person looks, in camera coordinates, so
looking at the screen means a negative z component.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def normalise(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), eps)


def angle_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle between vectors, in degrees (works row-wise)."""
    cos = np.sum(normalise(a) * normalise(b), axis=-1)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


@dataclass(frozen=True)
class Screen:
    w_cm: float
    h_cm: float
    cam_above_cm: float = 0.8

    # ---- screen <-> camera
    def to_camera(self, xy_cm: np.ndarray) -> np.ndarray:
        """Screen points (N,2) in cm -> camera coordinates (N,3) in cm, on the plane z = 0."""
        xy = np.atleast_2d(np.asarray(xy_cm, float))
        X = -(xy[:, 0] - self.w_cm / 2)
        Y = xy[:, 1] + self.cam_above_cm
        return np.stack([X, Y, np.zeros_like(X)], axis=1)

    def from_camera(self, p_cam: np.ndarray) -> np.ndarray:
        """Camera points on the screen plane (N,3) -> screen cm (N,2)."""
        p = np.atleast_2d(np.asarray(p_cam, float))
        return np.stack([self.w_cm / 2 - p[:, 0], p[:, 1] - self.cam_above_cm], axis=1)

    # ---- rays
    def intersect(self, eye_cam: np.ndarray, gaze_vec: np.ndarray) -> np.ndarray:
        """Where the gaze ray from the eye hits the screen plane, in screen cm (NaN if it points away)."""
        e = np.atleast_2d(np.asarray(eye_cam, float))
        g = np.atleast_2d(normalise(gaze_vec))
        with np.errstate(divide="ignore", invalid="ignore"):
            t = -e[:, 2] / g[:, 2]
        t = np.where(t > 0, t, np.nan)
        return self.from_camera(e + t[:, None] * g)

    def true_gaze(self, eye_cam: np.ndarray, target_xy_cm: np.ndarray) -> np.ndarray:
        """Unit vector from the eye to the target on the screen (camera coordinates)."""
        return normalise(self.to_camera(target_xy_cm) - np.atleast_2d(eye_cam))

    def visual_angle_deg(self, eye_cam: np.ndarray, a_xy_cm: np.ndarray, b_xy_cm: np.ndarray) -> np.ndarray:
        """Angle at the eye between two screen points: the standard way to express a screen error in degrees."""
        e = np.atleast_2d(eye_cam)
        return angle_deg(self.to_camera(a_xy_cm) - e, self.to_camera(b_xy_cm) - e)


# ---------------------------------------------------------------- pitch/yaw conventions
# Every model reports gaze as two angles, but the sign and order rules differ between models.
# A convention = (swap, sx, sy):
#   if swap: the model's first number is yaw, the second pitch
#   vector = (sx * cos p * sin y,  sy * sin p,  -cos p * cos y)
# ptgaze / ETH-XGaze / UniGaze use (False, -1, -1). The right one for each model is chosen on the
# CALIBRATION dots only (fit_convention), never on the dots used for testing.
CONVENTIONS = [(swap, sx, sy) for swap in (False, True) for sx in (-1, 1) for sy in (-1, 1)]


def angles_to_vector(py: np.ndarray, conv=(False, -1, -1)) -> np.ndarray:
    a = np.atleast_2d(np.asarray(py, float))
    swap, sx, sy = conv
    p, y = (a[:, 1], a[:, 0]) if swap else (a[:, 0], a[:, 1])
    return np.stack([sx * np.cos(p) * np.sin(y), sy * np.sin(p), -np.cos(p) * np.cos(y)], axis=1)


def vector_to_angles(v: np.ndarray) -> np.ndarray:
    """Inverse of angles_to_vector for the ptgaze convention: returns (pitch, yaw)."""
    v = normalise(v)
    return np.stack([np.arcsin(-v[:, 1]), np.arctan2(-v[:, 0], -v[:, 2])], axis=1)


def fit_convention(py: np.ndarray, true_vec: np.ndarray):
    """Pick the convention with the lowest median angular error. Returns (conv, median_error_deg)."""
    ok = np.isfinite(py).all(1) & np.isfinite(true_vec).all(1)
    if ok.sum() < 3:
        return (False, -1, -1), np.nan
    best = min(CONVENTIONS, key=lambda c: np.median(angle_deg(angles_to_vector(py[ok], c), true_vec[ok])))
    return best, float(np.median(angle_deg(angles_to_vector(py[ok], best), true_vec[ok])))
