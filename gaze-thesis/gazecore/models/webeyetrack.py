"""WebEyeTrack / BlazeGaze (2025) - https://github.com/RedForestAI/WebEyeTrack

Predicts a screen point directly (normalised screen coordinates). Its own few-shot adaptation and
Kalman filter are switched off: every model goes through the same calibration here, and the
filter would blur the frame-level comparison.

Compatibility fixes for current libraries (the repo was tested on older ones):
  * `mediapipe.python` no longer exists; WebEyeTrack only imports it, so it is aliased.
  * current MediaPipe returns None for landmark visibility, which broke the eye-patch step.
  * model paths are passed as text, which current MediaPipe requires.
  * the BlazeGaze weights were saved with Keras 3, so TensorFlow >= 2.16 is needed.
"""
import sys

import numpy as np

from .base import Extractor, ModelInfo

INFO = ModelInfo(
    key="webeyetrack", name="WebEyeTrack", color="#D55E00", kind="screen",
    method="BlazeGaze CNN on an eye-region patch + head vector -> screen point; meta-learned for few-shot adaptation",
    trained_on="MPIIFaceGaze (bundled weights)",
    repo="https://github.com/RedForestAI/WebEyeTrack", licence="MIT",
)


class WebEyeTrackModel(Extractor):
    info = INFO

    def __init__(self, shared):
        import mediapipe as mp
        sys.modules.setdefault("mediapipe.python", mp)
        from webeyetrack import WebEyeTrack, WebEyeTrackConfig
        from webeyetrack.constants import BLAZEGAZE_PATH, FACE_LANDMARKER_PATH

        class _WET(WebEyeTrack):
            def detect_facial_landmarks(self, frame):
                r = self.face_landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=frame.astype(np.uint8)))
                if not r.face_landmarks:
                    return False, (None, None, r)
                f = lambda v: 0.0 if v is None else float(v)  # noqa: E731
                lms = np.array([[lm.x, lm.y, lm.z, f(lm.visibility), f(lm.presence)] for lm in r.face_landmarks[0]])
                return True, (lms, np.asarray(r.facial_transformation_matrixes[0], float), r)

        scr = shared.extra.get("screen", {})
        cfg = WebEyeTrackConfig(
            screen_px_dimensions=(int(scr.get("w_px", 1920)), int(scr.get("h_px", 1080))),
            screen_cm_dimensions=(float(scr.get("w_cm", 34.5)), float(scr.get("h_cm", 19.4))),
            mediapipe_flm_model_fp=str(FACE_LANDMARKER_PATH), blazegaze_mlp_fp=str(BLAZEGAZE_PATH))
        cfg.kalman_config.enabled = False
        self.wet = _WET(cfg)
        from webeyetrack.data_protocols import TrackingStatus
        self.ok = TrackingStatus.SUCCESS

    def extract(self, ctx):
        status, res, _ = self.wet.process_frame(ctx.bgr)     # BGR, as in WebEyeTrack's own demo
        if status != self.ok or res is None or res.gaze_state != "open":
            return None
        return np.asarray(res.norm_pog, float)                # normalised screen point, centre = 0
