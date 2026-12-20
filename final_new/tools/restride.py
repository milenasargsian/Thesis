"""Make sessions processed with every frame (stride 1) match sessions processed with every 2nd frame.

    python tools/restride.py --to 2

Step 1 with --stride 2 processes exactly every 2nd frame of the list that --stride 1 processes, so
keeping every 2nd row of a stride-1 result gives the same frames, without running the models again.
Only the dot results (features/<model>.npz and context.npz) are changed; the web page results are
left alone. The original files are kept in features/stride1_backup/.
Afterwards run steps 2, 3 and 5 again.
"""
import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gazecore.session import find_sessions  # noqa: E402


def stride_of(frames: np.ndarray) -> int:
    d = np.diff(frames)
    d = d[d > 0]
    return int(np.bincount(d).argmax()) if len(d) else 0


ap = argparse.ArgumentParser()
ap.add_argument("--to", type=int, default=2, help="the stride the other sessions use")
ap.add_argument("--data", default="data")
a = ap.parse_args()

changed = 0
for s in find_sessions(a.data):
    fd = s.features_dir
    files = sorted(p for p in fd.glob("*.npz") if not p.name.startswith("web_")) if fd.exists() else []
    if not files:
        continue
    st = stride_of(np.load(files[0])["frame"])
    if st != 1:
        print(f"[restride] {s.sid}: stride {st}, nothing to do")
        continue
    backup = fd / "stride1_backup"
    backup.mkdir(exist_ok=True)
    for f in files:
        if not (backup / f.name).exists():
            shutil.copy2(f, backup / f.name)
        z = dict(np.load(backup / f.name))
        n = len(z["frame"])
        np.savez(f, **{k: (v[::a.to] if len(v.shape) and len(v) == n else v) for k, v in z.items()})
    print(f"[restride] {s.sid}: {len(files)} files, {n} -> {len(range(0, n, a.to))} frames (originals in {backup})")
    changed += 1
print(f"[restride] {changed} session(s) changed." + (" Now run steps 2, 3 and 5 again." if changed else ""))