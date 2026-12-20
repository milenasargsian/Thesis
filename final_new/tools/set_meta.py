"""Correct one setting in every session's meta.json (e.g. a camera offset typed wrongly).

    python tools/set_meta.py cam_above_cm 1.1
    python tools/set_meta.py distance_cm 55 --sessions p06_20261216_174953

Each changed file is first copied to meta.json.bak. The model outputs do not depend on these
settings, so afterwards only steps 2, 3 and 5 need to run again.
"""
import argparse
import json
import shutil
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("key", help="a top-level setting in meta.json, e.g. cam_above_cm or distance_cm")
ap.add_argument("value", type=float)
ap.add_argument("--data", default="data")
ap.add_argument("--sessions", nargs="*", help="session folder names (default: all)")
a = ap.parse_args()

for f in sorted(Path(a.data).glob("*/meta.json")):
    if a.sessions and f.parent.name not in a.sessions:
        continue
    meta = json.loads(f.read_text(encoding="utf-8"))
    old = meta.get(a.key)
    if old == a.value:
        print(f"[set_meta] {f.parent.name}: {a.key} already {a.value}")
        continue
    if not f.with_suffix(".json.bak").exists():
        shutil.copy2(f, f.with_suffix(".json.bak"))
    meta[a.key] = a.value
    f.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[set_meta] {f.parent.name}: {a.key} {old} -> {a.value}")
print("[set_meta] done. Now run steps 2, 3 and 5 again.")
