"""Make fake sessions with KNOWN errors, to check that steps 2 and 3 measure what they should.

    python tests/make_synthetic.py --out data_synthetic --participants 8
    python pipelines/02_evaluate.py --data data_synthetic --results results_synthetic
    python pipelines/03_report.py   --data data_synthetic --results results_synthetic

No video and no models are involved: the feature files are generated from the true gaze plus
noise, a per-person offset and a slow drift, with a different amount for each model. The numbers
mean nothing about real models; they only test the analysis code.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gazecore.geometry import Screen, angles_to_vector, vector_to_angles  # noqa: E402

# noise (deg), person offset (deg), drift (deg per minute), output rate
PROFILES = {"l2cs": (2.0, 2.5, 0.10, .97), "unigaze": (1.5, 2.0, 0.08, .97), "ethxgaze": (2.2, 3.0, 0.12, .98),
            "webeyetrack": (2.5, 3.0, 0.10, .95), "eyetrax": (1.8, 0.0, 0.25, .93), "gazetracking": (5.0, 0.0, 0.30, .80)}
CALIB = [(x, y) for y in (.1, .5, .9) for x in (.1, .5, .9)]
VAL = [(x, y) for y in (.2, .4, .6, .8) for x in (.2, .4, .6, .8)]
PROBE = [(.5, .5), (.3, .3), (.7, .3), (.3, .7), (.7, .7)]


def make(out: Path, pid: str, rng: np.random.Generator, blocks: int = 3, fps: float = 30.0, move_cm: float = 0.0):
    W, H, dist = 34.5, 19.4, 60.0
    scr = Screen(W, H, 0.8)
    d = out / pid
    (d / "features").mkdir(parents=True, exist_ok=True)
    meta = {"participant": pid, "screen": {"w_px": 1536, "h_px": 864, "w_cm": W, "h_cm": H}, "distance_cm": dist,
            "cam_above_cm": 0.8, "synthetic": True}
    (d / "meta.json").write_text(json.dumps(meta))
    t, events, dots = 1000.0, [], []
    seq = [("calib", 0, p) for p in CALIB] + [("val", 0, p) for p in VAL]
    for b in range(1, blocks + 1):
        seq += [("gap", b, None)] + [("probe", b, p) for p in PROBE]
    for i, (phase, b, p) in enumerate(seq):
        if phase == "gap":
            t += 60
            continue
        did = f"{phase}{b or ''}_{i}"
        events.append({"type": "dot_on", "dot": did, "phase": phase, "block": b, "x_px": p[0] * 1536, "y_px": p[1] * 864,
                       "vw": 1536, "vh": 864, "t": t})
        key_t = t + 1.6 + rng.uniform(0, .5)
        events += [{"type": "key", "dot": did, "correct": True, "t": key_t},
                   {"type": "dot_off", "dot": did, "valid": True, "t": key_t + .01}]
        dots.append((did, phase, t + .5, key_t - .1, p))
        t = key_t + .3
    (d / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events))
    ft = np.arange(1000.0, t + 1, 1 / fps)
    np.savetxt(d / "frames.csv", np.column_stack([np.arange(len(ft)), ft]), delimiter=",", header="frame,t", comments="", fmt=["%d", "%.4f"])
    # frames inside windows, true target per frame
    rows = [(fi, p, (ft[fi] - 1000 - 9 * 2.2) / 60, ph) for did, ph, w0, w1, p in dots for fi in np.where((ft >= w0) & (ft <= w1))[0]]
    frames = np.array([r[0] for r in rows])
    tgt = np.array([[r[1][0] * W, r[1][1] * H] for r in rows])
    mins = np.clip(np.array([r[2] for r in rows]), 0, None)
    head = np.array([rng.normal(0, 2), rng.normal(-2, 1), dist + rng.normal(0, 3)])
    eye = head + np.cumsum(rng.normal(0, .02, (len(rows), 3)), 0)
    after = np.array([r[3] != "calib" for r in rows])
    eye[after] += np.array([move_cm, move_cm / 2, -move_cm])      # the person shifts after calibration
    ctx = np.column_stack([eye, rng.normal(0, .05, (len(rows), 3)), np.full(len(rows), .5)])
    np.savez(d / "features" / "context.npz", frame=frames, ctx=ctx, cols=np.array(["eye_x_cm", "eye_y_cm", "eye_z_cm", "head_rx", "head_ry", "head_rz", "brightness"]))
    true_vec = scr.true_gaze(eye, tgt)
    true_py = vector_to_angles(true_vec)
    for key, (noise, offset, drift, rate) in PROFILES.items():
        off = np.radians(rng.normal(0, offset, 2))
        py = true_py + off + np.radians(rng.normal(0, noise, (len(rows), 2))) + np.radians(drift) * mins[:, None]
        if key in ("l2cs", "unigaze", "ethxgaze"):
            F = py[:, ::-1] * [-1, 1] if key == "l2cs" else py          # L2CS gets a different angle convention
        elif key == "webeyetrack":
            hit = scr.intersect(eye, angles_to_vector(py))
            F = np.column_stack([hit[:, 0] / W - .5, hit[:, 1] / H - .5])
        else:                                                           # feature models: unknown linear/non-linear mix
            hit = scr.intersect(eye, angles_to_vector(py))
            A = rng.normal(0, 1, (2, 6 if key == "gazetracking" else 20))
            F = np.tanh(hit / [W, H] - .5) @ A + rng.normal(0, .01, (len(rows), A.shape[1]))
        F = F.astype(float)
        F[rng.random(len(F)) > rate] = np.nan
        ms = {"l2cs": 210, "unigaze": 230, "ethxgaze": 37, "webeyetrack": 40, "eyetrax": 9, "gazetracking": 25}[key]
        np.savez(d / "features" / f"{key}.npz", frame=frames, F=F, ms=rng.normal(ms, ms * .1, len(F)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_synthetic")
    ap.add_argument("--participants", type=int, default=8)
    ap.add_argument("--move-cm", type=float, default=0.0, help="head shift after calibration (cm)")
    a = ap.parse_args()
    rng = np.random.default_rng(17)
    for i in range(a.participants):
        make(Path(a.out), f"s{i + 1:02d}_synthetic", rng, move_cm=a.move_cm)
    print(f"wrote {a.participants} synthetic sessions to {a.out}/")


if __name__ == "__main__":
    main()
