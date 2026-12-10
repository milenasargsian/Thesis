"""The six models. Heavy libraries are imported only when a model is built."""
from __future__ import annotations

from .base import FrameContext, ModelInfo, SharedState
from .ethxgaze import INFO as ETH, ETHXGaze
from .eyetrax import INFO as EYT, EyeTrax
from .gazetracking import INFO as GT, GazeTracking
from .l2cs import INFO as L2, L2CS
from .unigaze import INFO as UG, UniGaze
from .webeyetrack import INFO as WET, WebEyeTrackModel

MODELS = {
    "l2cs": (L2, L2CS),
    "unigaze": (UG, UniGaze),
    "ethxgaze": (ETH, ETHXGaze),
    "webeyetrack": (WET, WebEyeTrackModel),
    "eyetrax": (EYT, EyeTrax),
    "gazetracking": (GT, GazeTracking),
}
MODEL_KEYS = list(MODELS)
INFOS: dict[str, ModelInfo] = {k: v[0] for k, v in MODELS.items()}


def build(keys, shared: SharedState) -> dict:
    """Create the requested extractors; one that fails to load is reported and skipped."""
    out = {}
    for k in keys:
        try:
            out[k] = MODELS[k][1](shared)
            print(f"[models] {k}: loaded")
        except Exception as e:  # noqa: BLE001 - one broken install must not stop the others
            print(f"[models] {k}: NOT loaded - {type(e).__name__}: {e}")
    return out
