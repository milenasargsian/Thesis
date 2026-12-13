"""Compare all models, calibrators, ensembles and interfaces on the recorded click data.

    python evaluate.py                       # reads data/*, writes results/
    python evaluate.py --interface html      # only sessions recorded with one interface
    python evaluate.py --fast                # skip the slower studies

Protocol (per session): calibrate on the calibration dots only, score on the test (and probe) dots only. Ensemble
weights come from leave-one-calibration-dot-out CV; the stacking ensemble and the population prior of the few-shot
calibrator are learned from OTHER sessions (leave-one-session-out), so nothing is scored on data it learned from.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from Thesis.initial.gazelab.analysis import LABELS, KIND_LABELS, Results, analyse
from Thesis.initial.gazelab.data import load_all
from Thesis.initial.gazelab.plots import save_all


def md_table(df: pd.DataFrame, floatfmt: str = "{:.2f}") -> str:
    cols = [" / ".join(map(str, c)) if isinstance(c, tuple) else str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for v in r:
            if isinstance(v, float):
                cells.append(floatfmt.format(v) if v == v else "")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_outputs(r: Results, out: Path) -> str:
    out.mkdir(parents=True, exist_ok=True)
    for name, df in [("per_click", r.tab), ("summary", r.summary), ("significance", r.significance), ("by_condition", r.by_condition),
                     ("calibrator_comparison", r.calibrators), ("calibration_points", r.fewshot), ("head_movement", r.head),
                     ("drift_over_time", r.drift), ("drift_summary", r.drift_sum), ("stabiliser", r.filtering), ("interface_comparison", r.interface)]:
        if len(df):
            df.to_csv(out / f"{name}.csv", index=False)
    figs = save_all(r, out)
    cols = ["label", "clicks", "mean_cm", "ci95_lo", "ci95_hi", "median_cm", "p90_cm", "mean_deg", "jitter_cm", "frames_with_output_%", "fps"]
    rep = [f"# Results\n\nSessions: {r.n_sessions} | models: {', '.join(r.models)} | calibrator: {KIND_LABELS.get(r.primary_kind, r.primary_kind)}\n",
           "## Conclusions (computed from the tables below)\n", r.verdict + "\n",
           "## Accuracy / precision / speed (test dots)\n", md_table(r.summary[cols]),
           "\nError in degrees = atan(error_cm / eye-screen distance). Jitter = RMS spread of per-frame predictions inside one click "
           "(WebGazer: one value per click). FPS = 1000 / median ms per frame on this machine; ensemble FPS is the sum of its members.\n"]
    if len(r.significance):
        rep += [f"## Significance (paired Wilcoxon vs {LABELS.get(r.best_overall, r.best_overall)})\n", md_table(r.significance, "{:.3g}")]
    if len(r.calibrators):
        rep += ["\n## Calibrator comparison: mean error (cm)\n",
                md_table(r.calibrators.pivot_table(index="method", columns="kind", values="mean_cm").reset_index())]
    if len(r.fewshot):
        rep += ["\n## Error (cm) by number of calibration dots, combined model\n",
                md_table(r.fewshot[r.fewshot.method == "ens_robust"].pivot(index="n_points", columns="kind", values="mean_cm").reset_index())]
    if len(r.head):
        rep += ["\n## Head movement: error (cm) by head distance from the calibration position, combined model\n",
                md_table(r.head[r.head.method == "ens_robust"].pivot_table(index=["bin_lo", "bin"], columns="kind", values="mean_cm").reset_index(level=0, drop=True).reset_index())]
    if len(r.drift_sum):
        rep += ["\n## Drift over a long session\n", md_table(r.drift_sum[r.drift_sum.method.isin(["ens_robust", r.best_single])])]
    if len(r.filtering):
        rep += ["\n## Stabiliser (combined model)\n", md_table(r.filtering)]
    if len(r.by_condition):
        rep += ["\n## Mean error (cm) by condition\n", md_table(r.by_condition.pivot_table(index="method", columns=["condition", "value"], values="mean_cm").reset_index())]
    if len(r.interface):
        rep += ["\n## Interface comparison\n", md_table(r.interface)]
    if r.notes:
        rep += ["\n## Notes\n"] + [f"- {n}" for n in r.notes]
    rep += ["\n## Plots\n"] + [f"- {f}" for f in figs]
    text = "\n".join(rep) + "\n"
    (out / "report.md").write_text(text)
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--models", nargs="+", default=None, help="subset of models (default: all with features in every session)")
    ap.add_argument("--interface", choices=["html", "streamlit"], default=None, help="only sessions from this interface")
    ap.add_argument("--fast", action="store_true")
    a = ap.parse_args()

    datasets = [d for d in load_all(a.data) if (d.phase == "test").any() and (d.phase == "calib").any()]
    if a.interface:
        datasets = [d for d in datasets if d.interface == a.interface]
    if not datasets:
        raise SystemExit("No usable sessions (need calibration + test clicks). Run collect.py / the Streamlit app, then extract.py.")
    models = [m for m in (a.models or sorted(set.intersection(*[set(d.F) for d in datasets]))) if all(m in d.F for d in datasets)]
    if len(models) < 2:
        raise SystemExit(f"Need >= 2 models with features in every session, found {models}. Run extract.py first.")
    print(f"[evaluate] {len(datasets)} sessions, models: {models}")
    r = analyse(datasets, models, progress=lambda msg, f: print(f"[evaluate] {int(f * 100):3d}%  {msg}"), fast=a.fast)
    print(write_outputs(r, Path(a.out)))
    print(f"[evaluate] wrote {a.out}/")


if __name__ == "__main__":
    main()
