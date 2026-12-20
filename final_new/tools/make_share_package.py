"""Make a zip to send to someone who wants to check the study (e.g. the thesis mentor).

    python tools/make_share_package.py
    python tools/make_share_package.py --with-video p01_20261215_220204     # also that session's face video

The zip contains:
  - all code, the README, MENTOR.md, the web pages with their element lists and LLM labels
  - every session WITHOUT its face video: events, settings and the models' outputs (features/).
    That is all steps 2, 3 and 5 need, so the analysis can be re-run and checked without any face
    images and without installing the gaze models (requirements-analysis.txt is enough).
  - the current results (reports, figures, summary tables) from results/, results_human/, results_strict/
Not included: face videos (unless --with-video, only for people who agreed), the Python
environment, downloaded model weights (models/, licensed for research use, downloaded by the
README), third_party/, backups made by tools/restride.py.
"""
from __future__ import annotations

import argparse
import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE_DIRS = ["apps", "gazecore", "pipelines", "tools", "tests", "webapps"]
TOP_FILES = ["README.md", "MENTOR.md", "requirements.txt", "requirements-analysis.txt"]
SKIP_PARTS = {"__pycache__", ".pytest_cache", ".ipynb_checkpoints", "stride1_backup"}
RESULT_DIRS = ["results", "results_human", "results_strict"]
RESULT_SUFFIXES = {".md", ".png", ".csv", ".txt"}
BIG_RESULT_FILES = {"predictions.csv", "samples.csv"}          # large; recomputed by the steps


def add(z: zipfile.ZipFile, p: Path, n: list):
    z.write(p, Path("gaze-thesis") / p.relative_to(ROOT))
    n[0] += 1
    n[1] += p.stat().st_size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-video", nargs="*", default=[], metavar="SESSION",
                    help="session folder names whose video.mp4 is included (only with that person's consent)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = Path(a.out or ROOT.parent / f"gaze-thesis-share_{datetime.now():%Y%m%d_%H%M}.zip")
    n = [0, 0]
    sessions = []
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in TOP_FILES:
            if (ROOT / f).exists():
                add(z, ROOT / f, n)
        for d in CODE_DIRS:
            for p in sorted((ROOT / d).rglob("*")):
                if p.is_file() and not SKIP_PARTS & set(p.parts):
                    add(z, p, n)
        data = ROOT / "data"
        for s in sorted(data.iterdir()) if data.exists() else []:
            if not (s / "meta.json").exists():
                continue
            sessions.append(s.name)
            for p in sorted(s.rglob("*")):
                if p.is_file() and not SKIP_PARTS & set(p.parts) and (p.name != "video.mp4" or s.name in a.with_video):
                    add(z, p, n)
        for rd in RESULT_DIRS:
            res = ROOT / rd
            for p in sorted(res.rglob("*")) if res.exists() else []:
                if p.is_file() and p.suffix in RESULT_SUFFIXES and p.name not in BIG_RESULT_FILES:
                    add(z, p, n)
    print(f"[share] {out}")
    print(f"[share] {n[0]} files, {n[1] / 1e6:.1f} MB before compression, {out.stat().st_size / 1e6:.1f} MB zipped")
    print(f"[share] sessions ({len(sessions)}, without face video unless listed): {', '.join(sessions) or 'none'}")
    if a.with_video:
        print(f"[share] face video included for: {', '.join(a.with_video)}")


if __name__ == "__main__":
    main()
