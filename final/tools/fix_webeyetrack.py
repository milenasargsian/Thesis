"""One-time fix so WebEyeTrack runs on Python 3.11 and newer.

    python tools/fix_webeyetrack.py

Three dataclass fields in WebEyeTrack use a ready-made object (a numpy array, a config object) as
their default value. Python 3.11+ refuses that ("mutable default ... use default_factory"). This
rewrites those three lines in the form Python asks for; the behaviour is identical. Safe to run
more than once.
"""
import importlib.util
import sys
from pathlib import Path

FIXES = {
    "data_protocols.py": [
        ("norm_pog: np.ndarray = np.array([0.5, 0.5])",
         "norm_pog: np.ndarray = field(default_factory=lambda: np.array([0.5, 0.5]))"),
    ],
    "webeyetrack.py": [
        ("from dataclasses import dataclass\n", "from dataclasses import dataclass, field\n"),
        ("kalman_config: KalmanFilterConfig = KalmanFilterConfig()",
         "kalman_config: KalmanFilterConfig = field(default_factory=KalmanFilterConfig)"),
        ("calib_config: CalibConfig = CalibConfig()",
         "calib_config: CalibConfig = field(default_factory=CalibConfig)"),
    ],
}

spec = importlib.util.find_spec("webeyetrack")
if spec is None or spec.origin is None:
    sys.exit("WebEyeTrack is not installed: run the two WebEyeTrack lines of README step 2 first.")
pkg = Path(spec.origin).parent
for name, pairs in FIXES.items():
    f = pkg / name
    src = f.read_text(encoding="utf-8")
    changed = 0
    for old, new in pairs:
        if new in src:
            continue
        if old not in src:
            sys.exit(f"Expected line not found in {f}:\n  {old.strip()}\nWebEyeTrack may have changed; send this message to your helper.")
        src = src.replace(old, new, 1)
        changed += 1
    if changed:
        f.write_text(src, encoding="utf-8")
    print(f"{'Fixed' if changed else 'Already fixed'}: {f}")
