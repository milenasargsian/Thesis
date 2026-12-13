"""Show WHY a model gives no output on some frames.

    python tools/why_missing.py --model gazetracking
    python tools/why_missing.py --model webeyetrack --camera 1
    python tools/why_missing.py --model gazetracking --video some_face_video.mp4

Prints one line per frame and saves every frame with its reason written on it to
results/why_missing/<model>/ so you can look at them.

For GazeTracking the reason is one of:
    no face        dlib did not find a face (too dark, face cut off, turned away, too small)
    no pupil       face found, but the pupil could not be separated from the eye image
    eyes closed    face and pupils found, but the eye-opening ratio is above GazeTracking's fixed
                   blink limit (3.8 = eye width / eye height); narrow or half-closed eyes, looking
                   down at a laptop screen, and some glasses push it over the limit
For the other models: whether the shared face pipeline found a face (MediaPipe), and the output.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gazecore.models import MODEL_KEYS, FrameContext, SharedState, build  # noqa: E402

BLINK_LIMIT = 3.8      # GazeTracking's own value (gaze_tracking.py, is_blinking)


def gazetracking_reason(model) -> tuple[str, float]:
    g = model.g
    if g.eye_left is None or g.eye_right is None:
        return "no face", np.nan
    if not g.pupils_located:
        return "no pupil", np.nan
    ratio = (g.eye_left.blinking + g.eye_right.blinking) / 2
    return ("eyes closed" if ratio > BLINK_LIMIT else "ok"), float(ratio)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gazetracking", choices=MODEL_KEYS)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--video")
    ap.add_argument("--frames", type=int, default=20)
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
        raise SystemExit("No frames: is the webcam free, or the video path right?")
    h, w = frames[0].shape[:2]
    print(f"Camera image: {w} x {h} pixels")

    shared = SharedState(extra={"screen": {"w_px": 1920, "h_px": 1080, "w_cm": 34.5, "h_cm": 19.4}})
    ext = build([a.model], shared)
    if a.model not in ext:
        raise SystemExit(f"{a.model} did not load (reason printed above).")
    model = ext[a.model]
    out = ROOT / "results" / "why_missing" / a.model
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.jpg"):
        old.unlink()

    counts, ratios = {}, []
    for i, f in enumerate(frames):
        ctx = FrameContext(f, shared)
        v = model.extract(ctx)
        if a.model == "gazetracking":
            reason, ratio = gazetracking_reason(model)
            if np.isfinite(ratio):
                ratios.append(ratio)
            detail = f"eye-opening ratio {ratio:.2f} (limit {BLINK_LIMIT})" if np.isfinite(ratio) else ""
            img = model.g.annotated_frame()
        else:
            reason = "ok" if v is not None else ("no output, face found by MediaPipe" if ctx.face is not None
                                                 else "no output, no face found by MediaPipe")
            detail = "" if v is None else f"output {np.round(v[:2], 3)}"
            img = f.copy()
        counts[reason] = counts.get(reason, 0) + 1
        print(f"frame {i:2d}: {reason:38s} {detail}")
        colour = (60, 200, 60) if reason == "ok" else (40, 40, 230)
        cv2.putText(img, f"{i}: {reason} {detail}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, f"{i}: {reason} {detail}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 1, cv2.LINE_AA)
        cv2.imwrite(str(out / f"frame_{i:02d}_{reason.replace(' ', '_').replace(',', '')}.jpg"), img)

    print("\nSummary: " + ", ".join(f"{k}: {n}" for k, n in sorted(counts.items(), key=lambda kv: -kv[1])))
    if ratios:
        print(f"Eye-opening ratio: median {np.median(ratios):.2f}, range {min(ratios):.2f}-{max(ratios):.2f} "
              f"(GazeTracking treats above {BLINK_LIMIT} as closed)")
    if getattr(model, "fallback_used", 0):
        print(f"MediaPipe face box used on {model.fallback_used} of {len(frames)} frames (dlib found no face there)")
    print(f"Frames saved to {out}")
    model.close()
    shared.close()


if __name__ == "__main__":
    main()
