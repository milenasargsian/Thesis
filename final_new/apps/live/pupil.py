"""Pupil (eye-centre) localisation in an eye crop, for the face panel of the live demo.

The face pipeline (MediaPipe, 468 landmarks) gives the eye contour but no iris points, so the
pupil is found in the image itself with the means-of-gradients method of Timm and Barth (2011,
"Accurate eye centre localisation by means of gradients", VISAPP). The idea: the iris is a dark
disc, so image gradients on its border point radially away from its centre. The centre is the
point c that maximises

    E(c) = w(c) * mean_i ( max(0, d_i(c) . g_i) )^2

where g_i are the normalised gradient vectors at strong-gradient pixels x_i, d_i(c) is the unit
vector from c to x_i, and w(c) favours dark pixels (the pupil is the darkest part of the eye).
It needs no training data and costs about a millisecond per eye on a 40 x 20 pixel crop.

This detector is used for display only. The gaze estimate itself comes from the gaze model.
"""
from __future__ import annotations

import cv2
import numpy as np

# MediaPipe Face Mesh eye contours (indices into the 468 landmarks)
RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
LEFT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]


def eye_centre(gray: np.ndarray, contour: np.ndarray, width: int = 48) -> tuple[float, float] | None:
    """Pupil centre (image x, y) inside one eye contour, or None if the eye is too small/closed."""
    x0, y0 = np.floor(contour.min(0)).astype(int)
    x1, y1 = np.ceil(contour.max(0)).astype(int)
    if x1 - x0 < 8 or y1 - y0 < 3:
        return None
    pad = max(2, (y1 - y0) // 4)
    x0, y0 = max(x0 - pad, 0), max(y0 - pad, 0)
    x1, y1 = min(x1 + pad, gray.shape[1]), min(y1 + pad, gray.shape[0])
    crop = gray[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    s = width / crop.shape[1]                                  # fixed working size: same cost at any face size
    small = cv2.resize(crop, (width, max(6, int(round(crop.shape[0] * s)))), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (3, 3), 0).astype(np.float32)
    mask = np.zeros(small.shape, np.uint8)
    cv2.fillPoly(mask, [np.round((contour - [x0, y0]) * s).astype(np.int32)], 1)
    if mask.sum() < 10:
        return None

    gx = cv2.Sobel(small, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(small, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    strong = (mag > mag.mean() + 0.5 * mag.std()) & mask.astype(bool)
    if strong.sum() < 5:
        return None
    ys, xs = np.nonzero(strong)
    g = np.stack([gx[ys, xs], gy[ys, xs]], 1) / mag[ys, xs, None]

    cy, cx = np.nonzero(mask)                                  # candidate centres: inside the eye contour
    d = np.stack([xs[None, :] - cx[:, None], ys[None, :] - cy[:, None]], -1).astype(np.float32)
    d /= np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-6)
    dot = np.maximum(0, (d * g[None]).sum(-1))
    score = (dot ** 2).mean(1) * (255 - small[cy, cx])         # dark prior w(c)
    k = int(np.argmax(score))
    return x0 + (cx[k] + 0.5) / s, y0 + (cy[k] + 0.5) / s


def pupils(bgr: np.ndarray, landmarks: np.ndarray) -> dict:
    """Both eyes: contour polygons and pupil centres in image coordinates."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    out = {}
    for name, idx in (("right", RIGHT_EYE), ("left", LEFT_EYE)):
        c = np.asarray(landmarks, float)[idx]
        out[name] = {"contour": c, "pupil": eye_centre(gray, c)}
    return out
