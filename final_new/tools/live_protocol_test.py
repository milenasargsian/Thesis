"""Offline test of calibration choices for the live demo, on the recorded study sessions.

    python tools/live_protocol_test.py                 # ETH-XGaze (the live demo's model), every session in data/
    python tools/live_protocol_test.py --model unigaze

Questions, each answered on the 11 recorded participants with the same frames the study used:
  1. fixation length per calibration dot: 0.3 s (what the live demo collected when the letter was pressed
     quickly), 0.6 s, 1.0 s, or the whole window (up to 2.5 s)
  2. more calibration dots: the 9 calibration dots, or 9 + 8 of the 16 test dots (17), tested on the other
     8 test dots (two folds, so every test dot is tested once)
  3. drift: the last 2 probe dots of each later block (5 probe dots per block), with no correction, after a
     shift measured on the block's first probe dot (a one-point drift check, like F3), after a shift
     measured on its first 3 probe dots, or after refitting the calibration with those 3 dots added
     (an adaptive model that learns from new points)

Measures (per participant, then mean over participants):
  acc_deg   mean over test dots of the angle between the dot and the mean estimate (as in step 2)
  r95_cm    95% of single estimates lie within this distance of the dot
  hit4_pct  share of single estimates inside a 4 x 4 cm box around the dot (about one product card)
Single estimates are smoothed with the live demo's own One Euro filter, in time order, as shown live.
  4. regions: the screen is cut into a grid of equal regions (2x2 ... 6x4); for each test dot, does the mean
     estimate of its window fall in the dot's region? (9 calibration dots, whole windows.) This is the
     share of "which part of the screen was looked at" answers that are right, per region size.
A paired Wilcoxon test (over participants) compares each condition with the first one of its question.
Writes results/live_protocol_test.csv and prints a table.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gazecore.metrics import dot_metrics  # noqa: E402
from gazecore.session import find_sessions  # noqa: E402
from gazecore.sessioncal import ModelCalibration, frame_table, model_features  # noqa: E402
from apps.live.engine import OneEuro  # noqa: E402


def smooth(P, t):
    """The live demo's filter over the frames in time order (it restarts after gaps > 0.5 s)."""
    f, out = OneEuro(), np.full_like(P, np.nan)
    for i in np.argsort(t):
        if np.isfinite(P[i]).all():
            out[i] = f(P[i], t[i])
    return out


def measures(P, tgt, eye, groups, scr, t):
    """acc_deg (per-dot mean of the raw estimates), r95_cm and hit4_pct (smoothed single estimates)."""
    ok = np.isfinite(P).all(1)
    P, tgt, eye, groups, t = P[ok], tgt[ok], eye[ok], groups[ok], t[ok]
    if not len(P):
        return {}
    accs = [dot_metrics(P[groups == g], tgt[groups == g][0], eye[groups == g], scr).get("err_deg", np.nan)
            for g in np.unique(groups)]
    S = smooth(P, t)
    d = np.hypot(*(S - tgt).T)
    inside = (np.abs(S - tgt) <= 2.0).all(1)
    return {"acc_deg": float(np.nanmean(accs)), "r95_cm": float(np.percentile(d, 95)), "hit4_pct": 100 * float(inside.mean())}


def run_session(s, key):
    t = frame_table(s)
    if t.empty or not (s.features_dir / f"{key}.npz").exists():
        return []
    F, _ = model_features(s, key, t.frame.to_numpy())
    eye = t[["eye_x_cm", "eye_y_cm", "eye_z_cm"]].to_numpy(float)
    tgt = t[["tx", "ty"]].to_numpy(float)
    grp = t.dot_id.to_numpy()
    w0 = s.dots_df().set_index("dot_id")["w0"]
    rel = t.t.to_numpy() - w0.reindex(grp).to_numpy()          # seconds since the dot's window opened
    phase = t.phase.to_numpy()
    tt = t.t.to_numpy(float)
    scr = s.screen
    rows = []

    def fit(use):
        return ModelCalibration(s, key, "geometric").fit(F, eye, tgt, grp, use)

    def add(question, condition, use_fit, use_test, P=None, **extra):
        try:
            mc = fit(use_fit)
        except ValueError:
            return
        P = mc.predict(F, eye) if P is None else P(mc)
        m = measures(P[use_test], tgt[use_test], eye[use_test], grp[use_test], scr, tt[use_test])
        if m:
            rows.append({"participant": s.sid, "question": question, "condition": condition,
                         "calib_dots": len(np.unique(grp[use_fit])), "frames_per_dot": use_fit.sum() / len(np.unique(grp[use_fit])),
                         **m, **extra})

    val = phase == "val"
    # 4. regions, from the standard fit (9 dots, whole windows)
    try:
        P9 = fit(phase == "calib").predict(F, eye)
        for nx, ny in [(2, 2), (3, 2), (4, 2), (4, 3), (6, 4)]:
            hits = []
            for g in np.unique(grp[val]):
                m = (grp == g) & np.isfinite(P9).all(1)
                if m.sum() < 3:
                    continue
                p, q = np.nanmean(P9[m], 0), tgt[m][0]
                cell = lambda v: (min(int(v[0] / scr.w_cm * nx), nx - 1), min(int(v[1] / scr.h_cm * ny), ny - 1))
                hits.append(cell(p) == cell(q))
            if hits:
                rows.append({"participant": s.sid, "question": "4 regions", "condition": f"{nx}x{ny} grid ({scr.w_cm / nx:.1f} x {scr.h_cm / ny:.1f} cm)",
                             "region_hit_pct": 100 * float(np.mean(hits))})
    except ValueError:
        pass
    # 1. fixation length per calibration dot
    for sec, name in [(0.3, "0.3 s per dot"), (0.6, "0.6 s per dot"), (1.0, "1.0 s per dot"), (99, "whole window")]:
        add("1 fixation length", name, (phase == "calib") & (rel <= sec), val)

    # 2. more dots: two folds over the 16 test dots
    vids = list(dict.fromkeys(grp[val]))                       # test dots in the order they were shown
    halves = [set(vids[0::2]), set(vids[1::2])]
    for k in (0, 1):
        extra_dots, test_dots = halves[k], halves[1 - k]
        test = np.isin(grp, list(test_dots))
        add("2 number of dots", "9 dots", phase == "calib", test, fold=k)
        add("2 number of dots", "17 dots", (phase == "calib") | np.isin(grp, list(extra_dots)), test, fold=k)

    # 3. drift on the probe blocks: the last 2 probe dots of each block, corrected in different ways
    probe = phase == "probe"
    if not probe.any():
        return rows
    blocks = t.block.to_numpy()
    try:
        P = fit(phase == "calib").predict(F, eye)
    except ValueError:
        return rows
    out = {k: P.copy() for k in ("no correction", "1-point shift (F3)", "3-point shift", "refit with 3 new points")}
    test = np.zeros(len(t), bool)
    for b in np.unique(blocks[probe]):
        ids = list(dict.fromkeys(grp[probe & (blocks == b)]))     # in the order shown
        if len(ids) < 5:
            continue
        first, first3, last2 = np.isin(grp, ids[:1]), np.isin(grp, ids[:3]), np.isin(grp, ids[3:])
        test |= last2
        out["1-point shift (F3)"][last2] = P[last2] + (tgt[first][0] - np.nanmean(P[first], 0))
        res = [tgt[grp == g][0] - np.nanmean(P[grp == g], 0) for g in ids[:3]]
        out["3-point shift"][last2] = P[last2] + np.nanmean(res, 0)
        try:
            out["refit with 3 new points"][last2] = fit((phase == "calib") | first3).predict(F, eye)[last2]
        except ValueError:
            pass
    if test.any():
        for name, PP in out.items():
            m = measures(PP[test], tgt[test], eye[test], grp[test], scr, tt[test])
            if m:
                rows.append({"participant": s.sid, "question": "3 drift", "condition": name,
                             "minutes_after_calib": float(t.minutes[test].mean()), **m})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--model", default="ethxgaze")
    ap.add_argument("--out", default=str(ROOT / "results" / "live_protocol_test.csv"))
    a = ap.parse_args()
    rows = []
    for s in find_sessions(a.data):
        r = run_session(s, a.model)
        print(f"[test] {s.sid}: {len(r)} results")
        rows += r
    if not rows:
        print("no sessions with features found")
        return
    df = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    import warnings
    from scipy.stats import wilcoxon
    warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
    cols = ["acc_deg", "r95_cm", "hit4_pct", "region_hit_pct"]
    per = df.groupby(["question", "condition", "participant"], sort=False)[[c for c in cols if c in df]].mean()
    summary = per.groupby(["question", "condition"], sort=False).agg(["mean", "std"]).round(2).dropna(axis=1, how="all")
    summary["participants"] = per.groupby(["question", "condition"], sort=False).size()
    pvals = []
    for (q, c), _ in summary.iterrows():
        base = summary.loc[q].index[0]
        if q.startswith("4") or c == base:
            pvals.append("")
            continue
        x, y = per.loc[(q, base)]["acc_deg"], per.loc[(q, c)]["acc_deg"]
        both = x.index.intersection(y.index)
        pvals.append(f"{wilcoxon(x[both], y[both]).pvalue:.3f}")
    summary["p_acc_vs_first"] = pvals
    pd.set_option("display.width", 200)
    print(f"\nModel: {a.model}. Mean (and SD) over participants.\n")
    print(summary.to_string())
    print(f"\nwritten to {a.out}")


if __name__ == "__main__":
    main()
