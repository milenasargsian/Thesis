"""Does a model lose the face more often when people look low on the screen?

    python tools/coverage_by_row.py

Reads results/sessions/*/predictions.csv (step 2) and prints, per model, the share of frames with
output while the person looked at dots in the top, middle and bottom third of the screen. A model
that drops many frames only at the bottom (eyelids lower when looking down) would make the
web-page analysis undercount the lower part of the page.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results")
a = ap.parse_args()
files = sorted(Path(a.results).glob("sessions/*/predictions.csv"))
if not files:
    raise SystemExit("No results/sessions/*/predictions.csv - run pipelines/02_evaluate.py first.")
p = pd.concat(pd.read_csv(f) for f in files)
p["has_output"] = np.isfinite(p.px) & np.isfinite(p.py)
lo, hi = p.ty.min(), p.ty.max()
p["row"] = pd.cut(p.ty, [lo - 1, lo + (hi - lo) / 3, lo + 2 * (hi - lo) / 3, hi + 1], labels=["top", "middle", "bottom"])
per = p.groupby(["model", "participant", "row"], observed=True).has_output.mean().unstack("row")
print("Share of frames with output, per participant (top / middle / bottom third of the screen):\n")
print((per * 100).round(0).to_string())
print("\nAverage over participants:\n")
print((per.groupby("model").mean() * 100).round(0).to_string())