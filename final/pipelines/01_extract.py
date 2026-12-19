"""Step 1: run the gaze models on the recorded frames (offline, the same frames for every model).

    python pipelines/01_extract.py                          # every session in data/, all six models
    python pipelines/01_extract.py --models ethxgaze eyetrax gazetracking webeyetrack   # fast ones first
    python pipelines/01_extract.py --models unigaze l2cs    # slow ones (can run overnight)
    python pipelines/01_extract.py --stride 2               # every 2nd frame: half the time
    python pipelines/01_extract.py --device cuda            # with an NVIDIA GPU

Only frames inside the dot windows are processed (about 45 per dot). Results go to
data/<session>/features/<model>.npz plus context.npz (eye position, head rotation, brightness).

    python pipelines/01_extract.py --web --models webeyetrack unigaze --stride 3

--web processes the frames while the web page was on screen instead (free viewing + task), for the
models you want to use for the attention analysis. Results: features/web_<model>.npz, web_context.npz.
A model that is already done is skipped, so you can stop and continue at any time.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gazecore.models import MODEL_KEYS, FrameContext, SharedState, build  # noqa: E402
from gazecore.session import Session, find_sessions  # noqa: E402


def extract(s: Session, keys: list[str], stride: int, device: str, force: bool, web: bool = False) -> None:
    if web and not s.web_phases:
        print(f"[extract] {s.sid}: no web page task in this session")
        return
    frames = s.frames_in_web(stride=stride) if web else s.frames_in_windows(stride=stride)
    pre = "web_" if web else ""
    fd = s.features_dir
    ctx_file = fd / f"{pre}context.npz"
    if ctx_file.exists() and not force:
        old = np.load(ctx_file)["frame"]
        if len(old) != len(frames) or (old != frames).any():
            print(f"[extract] {s.sid}: frame selection changed (different --stride?). Use --force to redo all models.")
            return
    todo = [k for k in keys if force or not (fd / f"{pre}{k}.npz").exists()]
    need_ctx = force or not ctx_file.exists()
    if not todo and not need_ctx:
        print(f"[extract] {s.sid}: nothing to do")
        return
    shared = SharedState(device=device, extra={"screen": s.meta["screen"]})
    ext = build(todo, shared)
    if not ext and not need_ctx:
        return
    want = set(frames.tolist())
    N, row_of = len(frames), {f: i for i, f in enumerate(frames)}
    F = {k: [None] * N for k in ext}
    ms = {k: np.full(N, np.nan) for k in ext}
    ctxm = np.full((N, len(FrameContext.CONTEXT_COLS)), np.nan)
    cap = cv2.VideoCapture(str(s.video))
    fi, done, t0 = 0, 0, time.time()
    print(f"[extract] {s.sid}{' (web page)' if web else ''}: {N} frames x {len(ext)} models ({', '.join(ext) or 'context only'})")
    while done < N:
        ok, img = cap.read()
        if not ok:
            break
        if fi in want:
            i = row_of[fi]
            ctx = FrameContext(img, shared)
            if need_ctx:
                ctxm[i] = ctx.context_vector()
            for k, e in ext.items():
                t = time.perf_counter()
                try:
                    F[k][i] = e.extract(ctx)
                except Exception as exc:  # noqa: BLE001
                    print(f"[extract] {k} failed on frame {fi}: {type(exc).__name__}: {exc}")
                ms[k][i] = (time.perf_counter() - t) * 1000 + e.shared_ms(ctx)
            done += 1
            if done % 100 == 0 or done == N:
                el = time.time() - t0
                print(f"[extract] {s.sid}: {done}/{N} frames, {el:.0f}s elapsed, ~{el / done * (N - done) / 60:.1f} min left")
        fi += 1
    cap.release()
    if need_ctx:
        np.savez(ctx_file, frame=frames, ctx=ctxm, cols=np.array(FrameContext.CONTEXT_COLS))
    for k in ext:
        d = max((len(v) for v in F[k] if v is not None), default=2)
        arr = np.full((N, d), np.nan)
        for i, v in enumerate(F[k]):
            if v is not None:
                arr[i, :len(v)] = v
        np.savez(fd / f"{pre}{k}.npz", frame=frames, F=arr, ms=ms[k])
        print(f"[extract] {s.sid}: {k}: output on {np.isfinite(arr).all(1).mean() * 100:.0f}% of frames, "
              f"median {np.nanmedian(ms[k]):.0f} ms/frame")
        ext[k].close()
    shared.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--sessions", nargs="*", help="session folder names (default: all)")
    ap.add_argument("--models", nargs="+", default=MODEL_KEYS, choices=MODEL_KEYS)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--force", action="store_true", help="recompute even if results exist")
    ap.add_argument("--web", action="store_true", help="the web page frames instead of the dot frames")
    a = ap.parse_args()
    sessions = [s for s in find_sessions(a.data) if not a.sessions or s.sid in a.sessions]
    if not sessions:
        raise SystemExit(f"No sessions in {a.data}/ - record one first (README step 5).")
    for s in sessions:
        extract(s, a.models, a.stride, a.device, a.force, a.web)


if __name__ == "__main__":
    main()
