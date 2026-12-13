"""Run every model on the recorded frames (offline, same frames for all models).

    python extract.py                                  # all sessions in data/, all models
    python extract.py --models ethxgaze unigaze        # only some
    python extract.py --device cuda --l2cs-weights models/L2CSNet_gaze360.pkl
    python extract.py --force                          # recompute everything

Result: data/<session>/features.npz (one row per frame; NaN rows = model failed / no face).
Models already in the file are skipped, so you can add a model later without redoing the others.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from Thesis.initial.gazelab.data import frame_table
from Thesis.initial.gazelab.models import FRAME_MODELS, Backbones, FrameContext, build_extractors


def extract_session(sdir: Path, names: list[str], device: str, l2cs_weights: str, force: bool) -> None:
    table = frame_table(sdir)
    out_file = sdir / "features.npz"
    store = dict(np.load(out_file)) if out_file.exists() and not force else {}
    todo = [n for n in names if f"F_{n}" not in store]
    if not todo:
        print(f"[extract] {sdir.name}: nothing to do")
        return
    ext = build_extractors(todo, device, l2cs_weights)
    if not ext:
        return
    bbs = Backbones(device)
    N = len(table)
    ctxmat = store.get("ctx", np.full((N, 7), np.nan))
    F = {n: [None] * N for n in ext}
    ms = {n: np.full(N, np.nan) for n in ext}
    t0 = time.time()
    for i, row in enumerate(table):
        img = cv2.imread(str(row["file"]))
        if img is None:
            continue
        ctx = FrameContext(img, bbs)
        if np.isnan(ctxmat[i]).all():
            ctxmat[i] = ctx.context_vector()
        for n, e in ext.items():
            t = time.perf_counter()
            try:
                F[n][i] = e.extract(ctx)
            except Exception as exc:  # noqa: BLE001
                print(f"[extract] {n} failed on {row['file'].name}: {exc}")
            ms[n][i] = (time.perf_counter() - t) * 1000 + (e.own_ms(ctx) if F[n][i] is not None else 0)
        if (i + 1) % 50 == 0:
            print(f"[extract] {sdir.name}: {i + 1}/{N} frames, {time.time() - t0:.0f}s")
    for n in ext:
        d = max((len(v) for v in F[n] if v is not None), default=2)
        arr = np.full((N, d), np.nan)
        for i, v in enumerate(F[n]):
            if v is not None:
                arr[i, :len(v)] = v
        store[f"F_{n}"], store[f"ms_{n}"] = arr, ms[n]
        print(f"[extract] {sdir.name}: {n}: {np.isfinite(arr).all(1).mean() * 100:.0f}% frames with output, "
              f"median {np.nanmedian(ms[n]):.0f} ms/frame")
    store["ctx"] = ctxmat
    store["click_idx"] = np.array([r["click"]["idx"] for r in table])
    store["frame_k"] = np.array([r["k"] for r in table])
    np.savez(out_file, **store)
    for e in ext.values():
        e.close()
    bbs.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--models", nargs="+", default=FRAME_MODELS, choices=FRAME_MODELS)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--l2cs-weights", default="models/L2CSNet_gaze360.pkl")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    sessions = [d for d in sorted(Path(a.data).iterdir()) if (d / "clicks.jsonl").exists()]
    if not sessions:
        raise SystemExit("No sessions found: run `python collect.py` first.")
    for s in sessions:
        extract_session(s, a.models, a.device, a.l2cs_weights, a.force)


if __name__ == "__main__":
    main()
