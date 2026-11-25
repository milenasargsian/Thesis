"""One wrapper per gaze model, all with the same interface.

    extractor.extract(ctx) -> 1-D feature vector or None (no face / failure)

For the angle models the vector is (pitch, yaw) in the camera frame. Units and sign
conventions may differ between models; the shared calibration (calibrate.py) absorbs that.

Shared preprocessing: ptgaze's MediaPipe landmarks + head-pose normalisation (ETH-XGaze
style) is computed once per frame (FrameContext) and reused by ETH-XGaze and UniGaze, so
they see exactly the same face patch. L2CS-Net, MPIIFaceGaze and EyeTrax use the
preprocessing from their own libraries, as their repos recommend.

Heavy imports (torch, ptgaze, unigaze, l2cs, eyetrax) happen lazily, only for the models
you actually select.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from .calibrate import EyeTraxCalibrator, GeometricCalibrator, IdentityCalibrator, RidgeCalibrator

MODEL_LABELS = {
    "l2cs": "L2CS-Net (Gaze360)",
    "unigaze": "UniGaze-B (joint)",
    "ethxgaze": "ETH-XGaze ResNet18 (ptgaze)",
    "mpiifacegaze": "MPIIFaceGaze ResNet (ptgaze)",
    "eyetrax": "EyeTrax (MediaPipe + ridge)",
    "webgazer": "WebGazer (browser)",
}
FRAME_MODELS = ["l2cs", "unigaze", "ethxgaze", "mpiifacegaze", "eyetrax"]   # run in Python
ALL_MODELS = FRAME_MODELS + ["webgazer"]                                       # webgazer runs in the page
_UNSET = object()


# (swap, sx, sy) prior for GeometricCalibrator: how each model's (pitch, yaw) relate to screen x/y. ptgaze-based models
# follow vec = (-cos p sin y, -sin p, -cos p cos y). L2CS-Net names its angles the other way round; this is a best
# guess that the data override (needs >= 3 calibration targets) if another convention fits clearly better.
GEO_HINTS = {"ethxgaze": (False, -1, -1), "mpiifacegaze": (False, -1, -1), "unigaze": (False, -1, -1),
             "l2cs": (True, -1, -1)}
CALIBRATORS = ("geometric", "ridge")
CALIBRATOR_OVERRIDES: dict = {}          # name -> factory(), lets tests / extensions plug in their own mapping


def make_calibrator(name: str, kind: str = "geometric", screen_cm=(34.5, 19.4), prior_scale=1.0):
    """Calibrator for a model. kind: 'geometric' (head-pose aware, few-shot) or 'ridge' (baseline).
    Models that output screen points themselves (webgazer, eyetrax) always use their own mapping."""
    if name in CALIBRATOR_OVERRIDES:
        return CALIBRATOR_OVERRIDES[name]()
    if name == "webgazer":
        return IdentityCalibrator()
    if name == "eyetrax":
        return EyeTraxCalibrator()
    if kind == "ridge":
        return RidgeCalibrator()
    return GeometricCalibrator(hint=GEO_HINTS.get(name, (False, -1, -1)), screen_cm=screen_cm, prior_scale=prior_scale)


# --------------------------------------------------------------------------- shared context
class PtgazeBackbone:
    """ptgaze GazeEstimator (MediaPipe landmarks + head pose + normalisation + model)."""

    def __init__(self, mode: str, device: str, frame_shape):
        from ptgaze.main import load_mode_config
        from ptgaze.mode import GazeEstimationMode
        from ptgaze.utils import (download_ethxgaze_model, download_mediapipe_face_landmarker,
                                  download_mpiifacegaze_model, expanduser_all)
        from ptgaze.gaze_estimator import GazeEstimator

        ns = argparse.Namespace(mode=mode, face_detector="mediapipe", device=device, image=None, video=None,
                                camera=None, output_dir=None, ext=None, no_screen=True)
        cfg = load_mode_config(ns)
        cfg.gaze_estimator.checkpoint = (download_ethxgaze_model() if mode == "eth-xgaze"
                                         else download_mpiifacegaze_model()).as_posix()
        h, w = frame_shape[:2]
        cfg.gaze_estimator.use_dummy_camera_params = True       # focal length = image width
        cfg.gaze_estimator.dummy_camera_size = [w, h]
        expanduser_all(cfg)
        download_mediapipe_face_landmarker()
        self.cfg, self.est = cfg, GazeEstimator(cfg)
        self.mode = GazeEstimationMode(cfg.mode)

    def estimate(self, bgr: np.ndarray):
        faces = self.est.detect_faces(bgr)
        if not faces:
            return None
        def area(f):
            b = np.asarray(f.bbox).reshape(-1, 2)
            return float(np.prod(b.max(0) - b.min(0)))
        face = max(faces, key=area)
        self.est.estimate_gaze(bgr, face)
        return face

    def close(self):
        self.est.close()


class Backbones:
    def __init__(self, device="cpu"):
        self.device, self._b = device, {}

    def get(self, mode: str, frame_shape) -> PtgazeBackbone:
        if mode not in self._b:
            self._b[mode] = PtgazeBackbone(mode, self.device, frame_shape)
        return self._b[mode]

    def close(self):
        for b in self._b.values():
            b.close()


class FrameContext:
    """Per-frame cache so shared work (face landmarks, normalisation, head pose) runs once."""

    def __init__(self, bgr: np.ndarray, backbones: Backbones):
        self.bgr, self.bb = bgr, backbones
        self._eth, self.eth_ms = _UNSET, 0.0

    @property
    def eth_face(self):
        if self._eth is _UNSET:
            t = time.perf_counter()
            try:
                self._eth = self.bb.get("eth-xgaze", self.bgr.shape).estimate(self.bgr)
            except Exception:
                self._eth = None
            self.eth_ms = (time.perf_counter() - t) * 1000
        return self._eth

    def context_vector(self) -> np.ndarray:
        """[head_rx, head_ry, head_rz, head_x_cm, head_y_cm, head_z_cm, brightness]: head pose and position (camera
        frame, cm) for the head-aware calibrator, the posture monitor and the condition-aware ensemble."""
        f = self.eth_face
        if f is None:
            return np.full(7, np.nan)
        b = np.asarray(f.bbox).reshape(-1, 2).astype(int)
        x0, y0 = np.maximum(b.min(0), 0)
        x1, y1 = b.max(0)
        patch = self.bgr[y0:y1, x0:x1]
        bright = float(patch.mean() / 255) if patch.size else np.nan
        euler = f.head_pose_rot.as_euler("XYZ")
        pos_cm = np.asarray(f.head_position, float).ravel()[:3] * 100.0     # ptgaze face model is in meters
        return np.array([*euler, *pos_cm, bright])


# --------------------------------------------------------------------------- extractors
class Extractor:
    name = ""

    def extract(self, ctx: FrameContext):
        raise NotImplementedError

    def own_ms(self, ctx: FrameContext) -> float:      # shared preprocessing time attributed to this model
        return 0.0

    def close(self):
        pass


def _cam_angles(face) -> np.ndarray:
    from ptgaze.common.gaze import gaze_vector_to_angles
    return gaze_vector_to_angles(np.asarray(face.gaze_vector, float))


class EthXGaze(Extractor):
    name = "ethxgaze"

    def extract(self, ctx):
        f = ctx.eth_face
        return None if f is None else _cam_angles(f)

    def own_ms(self, ctx):
        return ctx.eth_ms


class MpiiFaceGaze(Extractor):
    name = "mpiifacegaze"

    def extract(self, ctx):
        f = ctx.bb.get("mpiifacegaze", ctx.bgr.shape).estimate(ctx.bgr)
        return None if f is None else _cam_angles(f)


class UniGaze(Extractor):
    """UniGaze ViT on the ETH-XGaze-style normalised face patch computed by ptgaze."""
    name = "unigaze"

    def __init__(self, device="cpu", variant="unigaze_b16_joint"):
        import torch, unigaze
        from ptgaze.transforms import _create_ethxgaze_transform
        self.torch, self.device = torch, device
        self.net = unigaze.load(variant, device=device)
        self.tf_cfg = None
        self._tf_factory = _create_ethxgaze_transform

    def extract(self, ctx):
        from ptgaze.common.gaze import denormalize_gaze_vector, gaze_angles_to_vector, gaze_vector_to_angles
        f = ctx.eth_face
        if f is None:
            return None
        if self.tf_cfg is None:
            self.tf_cfg = ctx.bb.get("eth-xgaze", ctx.bgr.shape).cfg
            self.tf = self._tf_factory(self.tf_cfg)
        x = self.tf(f.normalized_image).unsqueeze(0).to(self.device)
        with self.torch.no_grad():
            pred = self.net(x)["pred_gaze"][0].cpu().numpy()           # (pitch, yaw), normalised space
        vec = denormalize_gaze_vector(gaze_angles_to_vector(pred), f.normalizing_rot)
        return gaze_vector_to_angles(vec)

    def own_ms(self, ctx):
        return ctx.eth_ms


class L2CS(Extractor):
    """L2CS-Net via `pip install git+https://github.com/edavalosanaya/L2CS-Net.git@main`."""
    name = "l2cs"

    def __init__(self, device="cpu", weights="models/L2CSNet_gaze360.pkl"):
        import torch
        from l2cs import Pipeline
        if not Path(weights).exists():
            raise FileNotFoundError(f"L2CS-Net weights not found at {weights} (see README: download from the repo's Google Drive link)")
        self.pipe = Pipeline(weights=Path(weights), arch="ResNet50", device=torch.device(device))

    def extract(self, ctx):
        try:
            r = self.pipe.step(ctx.bgr)
        except Exception:
            return None
        if r is None or len(r.pitch) == 0:
            return None
        i = int(np.argmax(r.scores)) if getattr(r, "scores", None) is not None and len(r.scores) else 0
        a = np.array([float(r.pitch[i]), float(r.yaw[i])])
        return np.radians(a) if np.abs(a).max() > 3.2 else a              # radians expected; degrees would exceed pi


class EyeTrax(Extractor):
    name = "eyetrax"

    def __init__(self, device="cpu"):
        from eyetrax import GazeEstimator
        self.est = GazeEstimator(model_name="ridge")

    def extract(self, ctx):
        feats, blink = self.est.extract_features(ctx.bgr)
        return None if feats is None or blink else np.asarray(feats, float).ravel()

    def close(self):
        self.est.close()


def build_extractors(names, device="cpu", l2cs_weights="models/L2CSNet_gaze360.pkl") -> dict[str, Extractor]:
    """Create the requested extractors; one that fails to load is reported and skipped."""
    out = {}
    for n in names:
        try:
            out[n] = {"ethxgaze": lambda: EthXGaze(), "mpiifacegaze": lambda: MpiiFaceGaze(),
                      "unigaze": lambda: UniGaze(device), "l2cs": lambda: L2CS(device, l2cs_weights),
                      "eyetrax": lambda: EyeTrax(device)}[n]()
        except Exception as e:  # noqa: BLE001
            print(f"[models] could not load '{n}': {type(e).__name__}: {e}")
    return out
