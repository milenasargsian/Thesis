"""Common interface for the six gaze models, plus the face pipeline they share.

    extractor.extract(ctx) -> 1-D feature vector, or None (no face / eyes closed / failure)

What the vector holds depends on the model's kind:
    "angles"   (pitch, yaw) of the gaze in camera coordinates (L2CS-Net, UniGaze, ETH-XGaze)
    "screen"   a screen point the model predicts itself (WebEyeTrack, normalised coordinates)
    "features" numbers that only mean something after calibration (EyeTrax, GazeTracking)

Calibration (gazecore/calibration.py) maps every kind to the screen in the same way.
"""
from __future__ import annotations

import os
import pathlib
import time
from dataclasses import dataclass, field

import numpy as np

_UNSET = object()


@dataclass(frozen=True)
class ModelInfo:
    key: str
    name: str
    color: str
    kind: str                 # "angles" | "screen" | "features"
    method: str
    trained_on: str
    repo: str
    licence: str
    notes: str = ""


class Extractor:
    info: ModelInfo

    def extract(self, ctx: "FrameContext"):
        raise NotImplementedError

    def shared_ms(self, ctx: "FrameContext") -> float:
        """Time of shared preprocessing this model depends on (added to its own time)."""
        return 0.0

    def close(self):
        pass


# ------------------------------------------------------------------ shared ptgaze face pipeline
class PtgazeBackbone:
    """MediaPipe landmarks + head pose + ETH-XGaze data normalisation + ETH-XGaze ResNet-18 (ptgaze).

    Used by ETH-XGaze itself, by UniGaze (same normalised face patch, as UniGaze expects) and for
    the per-frame context (3-D eye position, head rotation, brightness).
    """

    def __init__(self, frame_shape, device: str = "cpu"):
        import torch
        from omegaconf import OmegaConf
        import ptgaze
        from ptgaze.config_schema import AppConfig
        from ptgaze.gaze_estimator import GazeEstimator
        from ptgaze.utils import download_ethxgaze_model, download_mediapipe_face_landmarker, expanduser_all

        root = pathlib.Path(ptgaze.__file__).parent
        cfg = OmegaConf.merge(OmegaConf.structured(AppConfig), OmegaConf.load(root / "data/configs/eth-xgaze.yaml"))
        cfg.PACKAGE_ROOT = root.as_posix()
        cfg.device = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
        cfg.face_detector.mediapipe_max_num_faces = 1
        weights = os.environ.get("ETHXGAZE_WEIGHTS")            # optional: a local .safetensors file
        cfg.gaze_estimator.checkpoint = weights or download_ethxgaze_model().as_posix()
        h, w = frame_shape[:2]
        cfg.gaze_estimator.use_dummy_camera_params = True        # focal length = image width (see README)
        cfg.gaze_estimator.dummy_camera_size = [w, h]
        expanduser_all(cfg)
        download_mediapipe_face_landmarker()
        OmegaConf.set_readonly(cfg, True)
        self.cfg = cfg
        self.est = GazeEstimator(cfg)

    def estimate(self, bgr):
        faces = self.est.detect_faces(bgr)
        if not faces:
            return None
        face = max(faces, key=lambda f: float(np.prod(np.ptp(np.asarray(f.bbox).reshape(-1, 2), axis=0))))
        self.est.estimate_gaze(bgr, face)
        return face

    def close(self):
        self.est.close()


@dataclass
class SharedState:
    device: str = "cpu"
    backbone: PtgazeBackbone | None = None
    extra: dict = field(default_factory=dict)       # meta needed by some models (screen size ...)

    def get_backbone(self, frame_shape) -> PtgazeBackbone:
        if self.backbone is None:
            self.backbone = PtgazeBackbone(frame_shape, self.device)
        return self.backbone

    def close(self):
        if self.backbone is not None:
            self.backbone.close()


class FrameContext:
    """One webcam frame plus lazily computed shared results, so shared work runs once per frame."""

    CONTEXT_COLS = ["eye_x_cm", "eye_y_cm", "eye_z_cm", "head_rx", "head_ry", "head_rz", "brightness"]

    def __init__(self, bgr: np.ndarray, shared: SharedState):
        self.bgr, self.shared = bgr, shared
        self._face, self.face_ms = _UNSET, 0.0

    @property
    def face(self):
        if self._face is _UNSET:
            t = time.perf_counter()
            try:
                self._face = self.shared.get_backbone(self.bgr.shape).estimate(self.bgr)
            except Exception as e:  # noqa: BLE001
                if os.environ.get("GAZE_DEBUG"):
                    print("[face]", type(e).__name__, e)
                self._face = None
            self.face_ms = (time.perf_counter() - t) * 1000
        return self._face

    def context_vector(self) -> np.ndarray:
        """3-D position of the point between the eyes (camera cm), head rotation (rad), face brightness."""
        f = self.face
        if f is None:
            return np.full(len(self.CONTEXT_COLS), np.nan)
        eye_cm = (np.asarray(f.reye.center, float) + np.asarray(f.leye.center, float)) / 2 * 100.0
        b = np.asarray(f.bbox).reshape(-1, 2).astype(int)
        x0, y0 = np.maximum(b.min(0), 0)
        x1, y1 = b.max(0)
        patch = self.bgr[y0:y1, x0:x1]
        bright = float(patch.mean() / 255) if patch.size else np.nan
        return np.array([*eye_cm, *f.head_pose_rot.as_euler("XYZ"), bright])
