"""EyeTrax - https://github.com/ck-zhang/eyetrax

Returns EyeTrax's own feature vector (normalised 3-D eye/iris landmarks + head angles). Like
EyeTrax itself, it only becomes a screen point after calibration.
"""
import numpy as np

from .base import Extractor, ModelInfo

INFO = ModelInfo(
    key="eyetrax", name="EyeTrax", color="#E69F00", kind="features",
    method="MediaPipe 3-D eye and iris landmarks + head pose, regression to the screen",
    trained_on="nothing for gaze: per-user calibration only",
    repo="https://github.com/ck-zhang/eyetrax", licence="MIT",
)


class EyeTrax(Extractor):
    info = INFO

    def __init__(self, shared):
        from eyetrax import GazeEstimator
        self.est = GazeEstimator()

    def extract(self, ctx):
        feats, blink = self.est.extract_features(ctx.bgr)
        return None if feats is None or blink else np.asarray(feats, float).ravel()

    def close(self):
        self.est.close()
