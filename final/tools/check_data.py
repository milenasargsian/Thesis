"""Check every recorded session and say what still has to be run.

    python tools/check_data.py

For each session in data/: participant ID, how many dots were answered correctly, whether the web
page task and questionnaire are there, which models have already been run (dots / web page), and
whether step 2 has results. Then it lists problems (duplicate IDs, missing parts) and the next
commands to run.
"""
import argparse
import sys

import numpy as np
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gazecore.models import MODEL_KEYS  # noqa: E402
from gazecore.session import find_sessions  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--results", default="results")
ap.add_argument("--web-models", nargs="+", default=["unigaze", "eyetrax"])
a = ap.parse_args()

sessions = []
for s in find_sessions(a.data):
    try:
        sessions.append(s)
    except Exception as e:  # pragma: no cover
        print(f"cannot read {s}: {e}")
if not sessions:
    raise SystemExit(f"No sessions in {a.data}/")

ids = Counter(s.meta.get("participant") for s in sessions)
rows, problems = [], []
for s in sessions:
    pid = s.meta.get("participant")
    fd = s.features_dir
    dots = [d for d in s.dots if d.phase in ("calib", "val")]
    ok = sum(d.valid for d in dots)
    calib_ok = sum(d.valid for d in s.dots if d.phase == "calib")
    web = {w.name: w for w in s.web_phases}
    dot_models = [k for k in MODEL_KEYS if (fd / f"{k}.npz").exists()]
    web_models = [k for k in MODEL_KEYS if (fd / f"web_{k}.npz").exists()]
    def stride(f):                       # every n-th frame was processed (most common gap between frame numbers)
        if not f.exists():
            return "-"
        d = np.diff(np.load(f)["frame"])
        d = d[d > 0]
        return str(int(np.bincount(d).argmax())) if len(d) else "-"
    st_dots = stride(fd / f"{dot_models[0]}.npz") if dot_models else "-"
    st_web = stride(fd / f"web_{web_models[0]}.npz") if web_models else "-"
    evaluated = (Path(a.results) / "sessions" / s.sid / "summary.csv").exists()
    has_video = (s.dir / "video.mp4").exists()
    rows.append((s.sid, pid, f"{ok}/{len(dots)}", "yes" if "free" in web else "-",
                 (web["goal"].choice or "time out") if "goal" in web else "-",
                 "yes" if s.questionnaire else "-", f"{len(dot_models)}/{len(MODEL_KEYS)}",
                 ",".join(web_models) or "-", f"{st_dots}/{st_web}", "yes" if evaluated else "-"))
    if ids[pid] > 1:
        problems.append(f"{s.sid}: participant ID '{pid}' is used by {ids[pid]} sessions (edit 'participant' in its meta.json, or move a pilot session to data_pilot/)")
    if not s.sid.startswith(f"{pid}_"):
        problems.append(f"{s.sid}: folder name and meta.json participant ('{pid}') differ (folder renamed?); the meta.json value is what counts")
    if calib_ok < 6:
        problems.append(f"{s.sid}: only {calib_ok}/9 calibration dots answered correctly - calibration may be poor")
    if not s.web_phases:
        problems.append(f"{s.sid}: no web page task (it counts for Study 1 only)")
    elif "goal" not in web:
        problems.append(f"{s.sid}: web page task incomplete (no task phase)")
    if s.web_phases and not s.questionnaire:
        problems.append(f"{s.sid}: no questionnaire answers")
    if not has_video:
        problems.append(f"{s.sid}: video.mp4 missing - the models cannot be run")

hdr = ("session", "participant", "dots ok", "web page", "choice", "questionnaire", "models (dots)", "models (web)",
       "stride dots/web", "step 2")
w = [max(len(str(r[i])) for r in rows + [hdr]) for i in range(len(hdr))]
print("  ".join(h.ljust(w[i]) for i, h in enumerate(hdr)))
for r in rows:
    print("  ".join(str(v).ljust(w[i]) for i, v in enumerate(r)))
people = len(ids)
print(f"\n{len(sessions)} sessions, {people} different participant IDs, "
      f"{sum(1 for s in sessions if s.web_phases)} with the web page task")

print("\nProblems:" if problems else "\nNo problems found.")
for p in problems:
    print("  - " + p)

todo_dots = [s.sid for s, r in zip(sessions, rows) if r[6] != f"{len(MODEL_KEYS)}/{len(MODEL_KEYS)}"]
todo_web = [s.sid for s in sessions if s.web_phases and not all((s.features_dir / f"web_{k}.npz").exists() for k in a.web_models)]
todo_eval = [s.sid for s, r in zip(sessions, rows) if r[9] != "yes"]
strides = {r[8] for r in rows if "-" not in r[8]}
if len(strides) > 1:
    print(f"\nWARNING: sessions were processed with different strides ({', '.join(sorted(strides))}). "
          f"Precision and smoothing depend on it: re-run the odd ones with --force and the common stride.")
print("\nNext:")
if todo_dots:
    print(f"  {len(todo_dots)} sessions still need the six models on the dots:\n"
          f"    python pipelines/01_extract.py --stride 2")
if todo_web:
    print(f"  {len(todo_web)} sessions still need the models on the web page:\n"
          f"    python pipelines/01_extract.py --web --models {' '.join(a.web_models)} --stride 3")
if not todo_dots and (todo_eval or not todo_web):
    print("  python pipelines/02_evaluate.py\n  python pipelines/03_report.py")
    if not todo_web:
        print(f"  python pipelines/05_web_report.py --models {' '.join(a.web_models)}")
if todo_dots or todo_web:
    print("  (already finished models are skipped, so the commands only process what is missing)")