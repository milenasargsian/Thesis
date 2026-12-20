"""GazeTracking - https://github.com/antoinelame/GazeTracking

The classical baseline: dlib landmarks, pupil found by thresholding the eye image. No deep
learning, so it shows how much the deep models actually gain.

Face detection: GazeTracking uses dlib's HOG face detector, which misses faces on some webcams,
in dim or uneven light and at some head angles. With the environment variable
GAZETRACKING_FACEBOX=mediapipe, frames where dlib finds no face get the face box from the shared
MediaPipe pipeline instead (dlib is still tried first). The eye landmarks, pupil detection and
blink rule stay GazeTracking's own. The model is then named "GazeTracking (+MediaPipe face box)" in
all results, so the change is visible in the thesis.
"""
import os

import numpy as np

from .base import Extractor, ModelInfo

FACEBOX = os.environ.get("GAZETRACKING_FACEBOX", "").lower() == "mediapipe"

INFO = ModelInfo(
    key="gazetracking", name="GazeTracking (+MediaPipe face box)" if FACEBOX else "GazeTracking",
    color="#56B4E9", kind="features",
    method="dlib 68 landmarks + pupil by image thresholding (no deep learning)"
           + ("; MediaPipe face box when dlib finds no face" if FACEBOX else ""),
    trained_on="nothing for gaze (dlib landmarks trained on iBUG 300-W)",
    repo="https://github.com/antoinelame/GazeTracking", licence="MIT",
)


class GazeTracking(Extractor):
    info = INFO

    def __init__(self, shared):
        from gaze_tracking import GazeTracking as GT
        self.g = GT()
        self._ctx = None
        self.fallback_used = 0
        if FACEBOX:
            import dlib
            self._dlib = dlib
            self._own = self.g._face_detector
            self.g._face_detector = self._detect

    def _detect(self, gray):
        faces = self._own(gray)
        if len(faces) or self._ctx is None:
            return faces
        f = self._ctx.face                       # shared MediaPipe face (computed once per frame)
        if f is None:
            return faces
        (x0, y0), (x1, y1) = np.asarray(f.bbox, float).reshape(2, 2)
        self.fallback_used += 1
        return [self._dlib.rectangle(int(x0), int(y0), int(x1), int(y1))]

    def extract(self, ctx):
        self._ctx = ctx
        g = self.g
        g.refresh(ctx.bgr)
        if not g.pupils_located or g.is_blinking():
            return None
        out = [g.horizontal_ratio(), g.vertical_ratio()]
        for eye in (g.eye_left, g.eye_right):
            eh, ew = eye.frame.shape[:2]
            out += [eye.pupil.x / max(ew, 1), eye.pupil.y / max(eh, 1)]
        return np.asarray(out, float)

    def shared_ms(self, ctx):
        return ctx.face_ms if FACEBOX else 0.0
