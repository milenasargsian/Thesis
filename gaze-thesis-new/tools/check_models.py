"""Check that all six models load and see your face, before recording anyone.

    python tools/check_models.py               # 20 frames from webcam 0
    python tools/check_models.py --camera 1
    python tools/check_models.py --video some_face_video.mp4

Prints one line per model: loaded or not (with the reason), share of frames with output, speed.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gazecore.models import INFOS, MODEL_KEYS, FrameContext, SharedState, build  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--video")
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    a = ap.parse_args()
    cap = cv2.VideoCapture(a.video if a.video else a.camera)
    frames = []
    while len(frames) < a.frames:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if not frames:
        raise SystemExit("No frames: is the webcam free (close Zoom/Teams/browser tabs) or the video path right?")
    h, w = frames[0].shape[:2]
    img_bright = float(np.mean([f.mean() for f in frames]) / 255)
    snap = Path(__file__).resolve().parents[1] / "results" / "check_models_frame.jpg"
    snap.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(snap), frames[len(frames) // 2])
    print(f"Camera image: {w} x {h} pixels, overall brightness {img_bright:.2f} (0 = black, 1 = white)")
    print(f"One frame saved to {snap} - open it to see what the camera sees")
    if img_bright < 0.08:
        print("WARNING: the image is (almost) black: camera cover/privacy switch closed, the camera is used by another "
              "program (close the collector server, Zoom, Teams, browser tabs), or the room is dark.")
    shared = SharedState(device=a.device, extra={"screen": {"w_px": 1920, "h_px": 1080, "w_cm": 34.5, "h_cm": 19.4}})
    ext = build(MODEL_KEYS, shared)
    print(f"\n{'model':28s} {'output':>8s} {'ms/frame':>9s}")
    ctxs = [FrameContext(f, shared) for f in frames]
    for k in MODEL_KEYS:
        if k not in ext:
            print(f"{INFOS[k].name:28s} {'NOT LOADED':>8s}")
            continue
        got, ms = 0, []
        for c in ctxs:
            t = time.perf_counter()
            v = ext[k].extract(c)
            ms.append((time.perf_counter() - t) * 1000 + ext[k].shared_ms(c))
            got += v is not None
        print(f"{INFOS[k].name:28s} {got:>3d}/{len(ctxs):<4d} {np.median(ms[1:] or ms):9.0f}")
    face = ctxs[-1].context_vector()
    print(f"\nShared face pipeline: eye position {np.round(face[:3], 1)} cm (camera units; z is rescaled later), "
          f"brightness {face[6]:.2f}" if np.isfinite(face).all() else
          f"\nShared face pipeline: NO FACE FOUND - open {snap} to see why (face out of view, too dark, wrong camera?)")


if __name__ == "__main__":
    main()
