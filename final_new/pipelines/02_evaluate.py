"""Step 2: calibrate every model and measure it, one session (= one participant) at a time.

    python pipelines/02_evaluate.py              # every session that has features
    python pipelines/02_evaluate.py --sessions p01_20261209_101500

For each model:
  * calibration on the 9 calibration dots (leave-one-dot-out CV error is kept for ranking)
  * RAW angular error (no calibration) for the angle models: angle between the model's gaze
    direction and the true direction eye -> dot; for WebEyeTrack: its own screen point vs the dot
  * CALIBRATED error on the 16 test dots: accuracy, precision, availability
  * drift: error of the test and probe dots against minutes since calibration
Writes results/sessions/<session>/: predictions.csv, dots.csv, summary.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gazecore.metrics import dot_metrics, drift  # noqa: E402
from gazecore.models import INFOS, MODEL_KEYS  # noqa: E402
from gazecore.session import Session, find_sessions  # noqa: E402
from gazecore.sessioncal import CTX_COLS, ModelCalibration, frame_table, model_features  # noqa: E402

ANGLE_CALIBRATION = "geometric"     # set by --angle-calibration


def evaluate_session(s: Session, out_root: Path) -> pd.DataFrame | None:
    if not (s.features_dir / "context.npz").exists():
        print(f"[evaluate] {s.sid}: no features yet - run 01_extract.py first")
        return None
    tab = frame_table(s)
    if tab.empty:
        print(f"[evaluate] {s.sid}: no valid dots")
        return None
    scr = s.screen
    out = out_root / "sessions" / s.sid
    out.mkdir(parents=True, exist_ok=True)
    preds, dots, summ = [], [], []
    t = tab
    for key in MODEL_KEYS:
        if not (s.features_dir / f"{key}.npz").exists():
            continue
        F, ms = model_features(s, key, t.frame.to_numpy())
        info = INFOS[key]
        eye = t[["eye_x_cm", "eye_y_cm", "eye_z_cm"]].to_numpy(float)
        target = t[["tx", "ty"]].to_numpy(float)
        cal = (t.phase == "calib").to_numpy()
        res = {"participant": s.sid, "model": key, "kind": info.kind}
        try:
            mc = ModelCalibration(s, key, ANGLE_CALIBRATION).fit(F, eye, target, t.dot_id.to_numpy(), cal)
        except ValueError as e:
            print(f"[evaluate] {s.sid}: {key}: calibration failed ({e})")
            continue
        mapper = mc.mapper
        P = mc.predict(F, eye)
        raw_pt = mc.raw(F, eye)                        # uncalibrated screen point per frame (where the model has one)
        if mc.convention_json:
            res["convention"] = mc.convention_json
        if info.kind == "angles":
            res["angle_calibration"] = ANGLE_CALIBRATION
        res.update(cv_error_cm=mapper.cv_error_cm, cv_error_deg=float(np.degrees(np.arctan(mapper.cv_error_cm / s.distance_cm))),
                   ridge_alpha=mapper.alpha, ms_per_frame=float(np.nanmedian(ms)),
                   availability=float(np.isfinite(F).all(1).mean()))

        p = pd.DataFrame({"participant": s.sid, "model": key, "frame": t.frame, "t": t.t, "dot_id": t.dot_id,
                          "phase": t.phase, "block": t.block, "minutes": t.minutes, "tx": t.tx, "ty": t.ty,
                          "px": P[:, 0], "py": P[:, 1], "raw_x": raw_pt[:, 0], "raw_y": raw_pt[:, 1], **{c: t[c] for c in CTX_COLS}})
        preds.append(p)

        # ---- per-dot metrics
        for did, g in p.groupby("dot_id", sort=False):
            tgt, eyes = g[["tx", "ty"]].iloc[0].to_numpy(), g[["eye_x_cm", "eye_y_cm", "eye_z_cm"]].to_numpy()
            m = dot_metrics(g[["px", "py"]].to_numpy(), tgt, eyes, scr)
            # raw = the same measure on the uncalibrated points, so raw and calibrated are directly comparable
            raw_err = dot_metrics(g[["raw_x", "raw_y"]].to_numpy(), tgt, eyes, scr).get("err_deg", np.nan)
            dots.append({"participant": s.sid, "model": key, "dot_id": did, "phase": g.phase.iloc[0], "block": g.block.iloc[0],
                         "minutes": g.minutes.iloc[0], "tx": g.tx.iloc[0], "ty": g.ty.iloc[0],
                         "raw_err_deg": raw_err, **m})
        d = pd.DataFrame([x for x in dots if x["model"] == key])
        val = d[d.phase == "val"]
        res.update(n_calib_dots=mapper.n_dots, n_val_dots=len(val),
                   acc_deg=val.err_deg.mean(), acc_deg_median=val.err_deg.median(),
                   prec_s2s_deg=val.s2s_deg.mean(), prec_sd_deg=val.sd_deg.mean(),
                   raw_err_deg=val.raw_err_deg.mean() if val.raw_err_deg.notna().any() else np.nan,
                   bias_x_cm=val.bias_x_cm.mean(), bias_y_cm=val.bias_y_cm.mean())
        later = d[d.phase.isin(["val", "probe"])]
        res.update({f"drift_{k}": v for k, v in drift(later.minutes.to_numpy(float), later.err_deg.to_numpy(float)).items()})
        summ.append(res)
        print(f"[evaluate] {s.sid}: {key:12s} test accuracy {res['acc_deg']:5.2f}°  raw {res['raw_err_deg']:5.2f}°  "
              f"precision {res['prec_s2s_deg']:.2f}°  CV {res['cv_error_deg']:.2f}°")
    if not summ:
        return None
    pd.concat(preds).to_csv(out / "predictions.csv", index=False)
    pd.DataFrame(dots).to_csv(out / "dots.csv", index=False)
    summary = pd.DataFrame(summ)
    summary["eye_scale"] = tab.attrs.get("eye_scale", 1.0)
    summary.to_csv(out / "summary.csv", index=False)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")
    ap.add_argument("--sessions", nargs="*")
    ap.add_argument("--angle-calibration", choices=["geometric", "regression"], default="geometric",
                    help="angle models: correct the angles (default) or the older screen regression")
    a = ap.parse_args()
    global ANGLE_CALIBRATION
    ANGLE_CALIBRATION = a.angle_calibration
    sessions = [s for s in find_sessions(a.data) if not a.sessions or s.sid in a.sessions]
    if not sessions:
        raise SystemExit(f"No sessions in {a.data}/")
    for s in sessions:
        evaluate_session(s, Path(a.results))
    print(f"[evaluate] done -> {a.results}/sessions/. Next: python pipelines/03_report.py")


if __name__ == "__main__":
    main()
