"""ETH-XGaze baseline (ResNet-18) via ptgaze - https://github.com/hysts/pytorch_mpiigaze_demo"""
import numpy as np

from .base import Extractor, ModelInfo

INFO = ModelInfo(
    key="ethxgaze", name="ETH-XGaze (ptgaze)", color="#CC79A7", kind="angles",
    method="ResNet-18 on a head-pose-normalised face image (data normalisation)",
    trained_on="ETH-XGaze: 110 people, extreme head poses",
    repo="https://github.com/hysts/pytorch_mpiigaze_demo", licence="MIT (code); data CC BY-NC-SA 4.0",
)


class ETHXGaze(Extractor):
    info = INFO

    def __init__(self, shared):
        self.shared = shared

    def extract(self, ctx):
        f = ctx.face
        if f is None or f.gaze_vector is None:
            return None
        from ptgaze.common.gaze import gaze_vector_to_angles
        return gaze_vector_to_angles(np.asarray(f.gaze_vector, float))      # camera (pitch, yaw)

    def shared_ms(self, ctx):
        return ctx.face_ms
