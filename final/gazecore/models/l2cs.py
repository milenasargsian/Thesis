"""L2CS-Net (2022) - https://github.com/Ahmednull/L2CS-Net

Weights are not downloaded automatically: put L2CSNet_gaze360.pkl in models/ (see README) or set
L2CS_WEIGHTS. L2CS-Net uses its own face detector (RetinaFace) and its own angle convention; the
convention is matched to the others on the calibration dots (geometry.fit_convention).
"""
import os
from pathlib import Path

import numpy as np

from .base import Extractor, ModelInfo

WEIGHTS = Path(os.environ.get("L2CS_WEIGHTS", Path(__file__).resolve().parents[2] / "models" / "L2CSNet_gaze360.pkl"))

INFO = ModelInfo(
    key="l2cs", name="L2CS-Net", color="#009E73", kind="angles",
    method="ResNet-50 on the full face; pitch and yaw each predicted as bins + regression",
    trained_on="Gaze360 (people at many distances and poses)",
    repo="https://github.com/Ahmednull/L2CS-Net", licence="MIT",
)


class L2CS(Extractor):
    info = INFO

    def __init__(self, shared):
        import torch
        from l2cs import Pipeline
        if not WEIGHTS.exists():
            raise FileNotFoundError(f"L2CS-Net weights missing: {WEIGHTS} (README step 3)")
        dev = torch.device("cuda:0" if shared.device == "cuda" and torch.cuda.is_available() else "cpu")
        self.pipe = Pipeline(weights=WEIGHTS, arch="ResNet50", device=dev)

    def extract(self, ctx):
        h, w = ctx.bgr.shape[:2]
        try:
            r = self.pipe.step(ctx.bgr)
        except ValueError:                      # L2CS raises when no face passes its threshold
            return None
        if r.pitch is None or len(r.pitch) == 0:
            return None
        i = int(np.argmax([(b[2] - b[0]) * (b[3] - b[1]) for b in r.bboxes]))   # largest face
        return np.array([float(r.pitch[i]), float(r.yaw[i])])                    # radians, L2CS convention
