"""Live gaze engine: webcam -> gaze model -> personal calibration -> smoothed screen point.

Threads:
  Camera       reads the webcam (or a video file) as fast as it delivers frames
  GazeEngine   runs the gaze model on the newest frame (older frames are skipped, so the delay
               stays at one model step), keeps the last 60 s of samples for calibration, maps
               samples to the screen once calibrated, and draws the annotated face image

The calibration is the one used in the thesis (gazecore.sessioncal.ModelCalibration): for
angle models a ridge-regularised correction of the gaze angles followed by intersecting the gaze
ray with the screen plane; for the others a ridge mapping to screen coordinates. Dot windows use
the same rule as the offline analysis (0.5 s after the dot appears to 0.1 s before the key press,
at most 2.5 s).
"""
from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from gazecore.geometry import Screen
from gazecore.models import INFOS, FrameContext, SharedState, build
from gazecore.session import MAX_WINDOW_S, SETTLE_S
from gazecore.sessioncal import ModelCalibration

from .pupil import pupils

BEFORE_KEY_S = 0.1


# ------------------------------------------------------------------ camera
class Camera(threading.Thread):
    def __init__(self, source: str, width: int = 1280, height: int = 720):
        super().__init__(daemon=True)
        self.is_file = not source.isdigit()
        self.cap = cv2.VideoCapture(source if self.is_file else int(source))
        if not self.is_file:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
        if not self.cap.isOpened():
            raise SystemExit(f"Cannot open camera '{source}'. Close other apps using it, or try --camera 1.")
        self.lock = threading.Lock()
        self.frame, self.t, self.n = None, 0.0, 0

    def run(self):
        last = time.time()
        while True:
            ok, frame = self.cap.read()
            if self.is_file:                                   # a video file plays at ~30 fps and loops
                if not ok:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                time.sleep(max(0.0, 1 / 30 - (time.time() - last)))
                last = time.time()
            if not ok:
                time.sleep(0.01)
                continue
            with self.lock:
                self.frame, self.t, self.n = frame, time.time(), self.n + 1

    def latest(self):
        with self.lock:
            return self.frame, self.t, self.n


# ------------------------------------------------------------------ smoothing
class OneEuro:
    """One Euro filter (Casiez, Roussel and Vogel, CHI 2012): a low-pass filter whose cut-off rises
    with speed, so fixations are smoothed strongly while fast gaze shifts are followed with little
    delay. Works on any number of dimensions; units of x are arbitrary (here screen centimetres)."""

    def __init__(self, min_cutoff: float = 0.8, beta: float = 0.02, d_cutoff: float = 1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = self.dx = self.t = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self):
        self.x = self.dx = self.t = None

    def __call__(self, x: np.ndarray, t: float) -> np.ndarray:
        x = np.asarray(x, float)
        if self.x is None or t - self.t > 0.5:                 # first sample, or after a gap (blink, lost face)
            self.x, self.dx, self.t = x, np.zeros_like(x), t
            return x
        dt = max(t - self.t, 1e-3)
        dx = (x - self.x) / dt
        self.dx = self.dx + self._alpha(self.d_cutoff, dt) * (dx - self.dx)
        cutoff = self.min_cutoff + self.beta * np.linalg.norm(self.dx)
        self.x = self.x + self._alpha(cutoff, dt) * (x - self.x)
        self.t = t
        return self.x


# ------------------------------------------------------------------ engine
@dataclass
class Sample:
    t: float                # time the frame was captured (server clock)
    F: np.ndarray | None    # model output (None: no face / eyes closed)
    eye: np.ndarray         # 3-D eye position in camera cm, as the face pipeline reports it (not rescaled)


class _Setup:
    """What ModelCalibration needs from a session: the screen geometry."""

    def __init__(self, screen: Screen):
        self.screen = screen


class GazeEngine(threading.Thread):
    def __init__(self, camera: Camera, model: str = "ethxgaze", device: str = "cpu", mirror: bool = True):
        super().__init__(daemon=True)
        self.camera, self.key, self.mirror = camera, model, mirror
        self.shared = SharedState(device=device, extra={"screen": {"w_px": 1536, "h_px": 864, "w_cm": 34.5, "h_cm": 19.4}})
        models = build([model], self.shared)
        if model not in models:
            raise SystemExit(f"Model {model} could not be loaded (see the message above).")
        self.model = models[model]
        self.info = INFOS[model]
        self.buffer: deque[Sample] = deque(maxlen=3000)
        self.lock = threading.Lock()
        self.jpeg: bytes | None = None
        self.fps = 0.0
        self.face_found = 0.0
        self.on_gaze = None                    # callback(dict) set by the server
        # set by setup()
        self.screen = Screen(34.5, 19.4, 1.1)
        self.w_px, self.h_px, self.distance_cm = 1536, 864, 60.0
        # calibration state
        self.calib: ModelCalibration | None = None
        self.eye_scale = 1.0
        self.smoother = OneEuro()
        self.calib_info: dict = {"state": "not calibrated"}
        self.last_point = None

    # ---- configuration from the participant page
    def setup(self, w_cm: float, h_cm: float, w_px: int, h_px: int, distance_cm: float, cam_above_cm: float):
        self.screen = Screen(float(w_cm), float(h_cm), float(cam_above_cm))
        self.w_px, self.h_px, self.distance_cm = int(w_px), int(h_px), float(distance_cm)
        self.shared.extra["screen"] = {"w_px": self.w_px, "h_px": self.h_px, "w_cm": self.screen.w_cm, "h_cm": self.screen.h_cm}

    # ---- main loop
    def run(self):
        last_n, t_prev = -1, time.time()
        while True:
            frame, t, n = self.camera.latest()
            if frame is None or n == last_n:
                time.sleep(0.002)
                continue
            last_n = n
            ctx = FrameContext(frame, self.shared)
            try:
                F = self.model.extract(ctx)
            except Exception:  # noqa: BLE001 - one bad frame must not stop the demo
                F = None
            F = None if F is None or not np.all(np.isfinite(F)) else np.asarray(F, float)
            eye = ctx.context_vector()[:3]
            s = Sample(t, F, eye)
            self.buffer.append(s)
            now = time.time()
            self.fps = 0.9 * self.fps + 0.1 / max(now - t_prev, 1e-3) if self.fps else 1 / max(now - t_prev, 1e-3)
            t_prev = now
            self.face_found = 0.95 * self.face_found + 0.05 * (F is not None)
            point = self._map(s)
            self._draw(frame, ctx, s, point)

    def _map(self, s: Sample):
        """Calibrated, smoothed screen point in CSS pixels (or None), sent to the browser."""
        if self.calib is None:
            return None
        if s.F is None or not np.all(np.isfinite(s.eye)):
            msg = {"type": "gaze", "t": s.t, "valid": False}
        else:
            p = self.calib.predict(s.F[None], s.eye[None] * self.eye_scale)[0]
            if not np.all(np.isfinite(p)):
                msg = {"type": "gaze", "t": s.t, "valid": False}
            else:
                p = self.smoother(p, s.t)
                msg = {"type": "gaze", "t": s.t, "valid": True,
                       "x": float(p[0] / self.screen.w_cm * self.w_px), "y": float(p[1] / self.screen.h_cm * self.h_px)}
        self.last_point = msg
        if self.on_gaze:
            self.on_gaze(msg)
        return msg

    # ---- face panel
    def _draw(self, frame, ctx, s: Sample, point):
        img = frame.copy()
        f = ctx.face                                              # cached: computed once by the model step
        if f is not None:
            lm = np.asarray(f.landmarks, float)
            b = np.asarray(f.bbox).reshape(-1, 2).astype(int)
            cv2.rectangle(img, tuple(b.min(0)), tuple(b.max(0)), (90, 200, 120), 1, cv2.LINE_AA)
            eyes = pupils(frame, lm)
            for e in eyes.values():
                cv2.polylines(img, [np.round(e["contour"]).astype(np.int32)], True, (255, 210, 80), 1, cv2.LINE_AA)
                if e["pupil"] is not None:
                    c = tuple(int(round(v)) for v in e["pupil"])
                    cv2.circle(img, c, 3, (40, 40, 255), -1, cv2.LINE_AA)
                    cv2.circle(img, c, 7, (40, 40, 255), 1, cv2.LINE_AA)
            if self.info.kind == "angles" and s.F is not None:     # gaze direction arrow from between the eyes
                from gazecore.geometry import angles_to_vector
                v = angles_to_vector(s.F[None], (False, -1, -1))[0]
                mid = lm[[33, 133, 362, 263]].mean(0)
                L = 0.35 * float(np.ptp(b[:, 0]))
                tip = mid + L * np.array([v[0], v[1]]) / max(1e-6, math.hypot(v[0], v[1]) + 0.25)
                cv2.arrowedLine(img, tuple(np.round(mid).astype(int)), tuple(np.round(tip).astype(int)), (60, 160, 255), 2, cv2.LINE_AA, tipLength=0.25)
        if self.mirror:
            img = cv2.flip(img, 1)
        h = img.shape[0]
        calib = self.calib_info.get("summary", self.calib_info["state"]).replace("\u00b0", " deg")   # OpenCV fonts: ASCII only
        lines = [f"{self.info.name}  {self.fps:4.1f} fps  face {self.face_found:4.0%}", f"calibration: {calib}"]
        for i, txt in enumerate(lines):
            y = h - 14 - 22 * (len(lines) - 1 - i)
            cv2.putText(img, txt, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, txt, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 72])
        if ok:
            with self.lock:
                self.jpeg = buf.tobytes()

    # ---- calibration
    def dot_samples(self, dots: list[dict]):
        """Frames inside each valid dot's window -> F, eye, target (screen cm), dot index."""
        buf = list(self.buffer)
        ts = np.array([b.t for b in buf])
        rows = []
        for i, d in enumerate(dots):
            if not d.get("valid") or "t_key" not in d:
                continue
            w0 = d["t_on"] + SETTLE_S
            w1 = min(d["t_key"] - BEFORE_KEY_S, w0 + MAX_WINDOW_S)
            tx = d["x_px"] / d["vw"] * self.screen.w_cm
            ty = d["y_px"] / d["vh"] * self.screen.h_cm
            for k in np.nonzero((ts >= w0) & (ts <= w1))[0]:
                b = buf[k]
                if b.F is not None and np.all(np.isfinite(b.eye)):
                    rows.append((b.F, b.eye, (tx, ty), i))
        if not rows:
            return None
        F = np.stack([r[0] for r in rows])
        eye = np.stack([r[1] for r in rows])
        tgt = np.array([r[2] for r in rows])
        grp = np.array([r[3] for r in rows])
        return F, eye, tgt, grp

    def fit(self, dots: list[dict]) -> dict:
        data = self.dot_samples(dots)
        if data is None:
            return {"ok": False, "reason": "no usable frames in the dot windows (is the face visible?)"}
        F, eye, tgt, grp = data
        n_dots = len(np.unique(grp))
        if n_dots < 5:
            return {"ok": False, "reason": f"only {n_dots} dots had usable frames (need at least 5)"}
        # eye positions arrive in camera cm (FrameContext): rescale so their median distance equals the measured one,
        # exactly as the offline analysis does (ptgaze assumes focal length = image width)
        med_z = float(np.nanmedian(eye[:, 2]))
        self.eye_scale = self.distance_cm / med_z if med_z > 0 else 1.0
        cal = ModelCalibration(_Setup(self.screen), self.key).fit(F, eye * self.eye_scale, tgt, grp, np.ones(len(F), bool))
        self.calib = cal
        self.smoother.reset()
        return {"ok": True, "n_dots": int(n_dots), "n_frames": int(len(F))}

    def evaluate(self, dots: list[dict]) -> dict:
        """Accuracy on dots that were NOT used for fitting: visual angle between mean estimate and target."""
        data = self.dot_samples(dots)
        if data is None or self.calib is None:
            return {"ok": False}
        F, eye, tgt, grp = data
        eye = eye * self.eye_scale
        P = self.calib.predict(F, eye)
        errs_deg, errs_cm = [], []
        for g in np.unique(grp):
            m = (grp == g) & np.isfinite(P).all(1)
            if m.sum() < 3:
                continue
            p, t, e = P[m].mean(0), tgt[m][0], eye[m].mean(0)
            errs_deg.append(float(self.screen.visual_angle_deg(e, p, t)[0]))
            errs_cm.append(float(np.hypot(*(p - t))))
        if not errs_deg:
            return {"ok": False}
        return {"ok": True, "acc_deg": float(np.mean(errs_deg)), "acc_cm": float(np.mean(errs_cm)), "n_dots": len(errs_deg)}

    def frame_jpeg(self):
        with self.lock:
            return self.jpeg
