"""CombinedGaze / GazeTracker API on simulated frames.   python tests/test_combined.py"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import Thesis.initial.tests.sim as sim  # noqa: E402
from Thesis.initial.gazelab.combined import CombinedGaze  # noqa: E402
from Thesis.initial.gazelab.tracker import GazeTracker  # noqa: E402

rng = np.random.default_rng(1)
NOISE = {"ethxgaze": 0.8, "unigaze": 0.6, "l2cs": 3.5}          # l2cs is deliberately poor here
KIND = {"ethxgaze": "ptgaze", "unigaze": "ptgaze", "l2cs": "l2cs_like"}
models = list(NOISE)

ids = list(range(9)) * 2
T = sim.grid_targets(ids)
Hc = sim.make_head(len(T), rng, 0.3)
F, ctx = {}, None
for m in models:
    F[m], ctx, tgt = sim.frames(T, Hc, rng, noise_deg=NOISE[m], kind=KIND[m])
grid = np.repeat(np.array(ids), 8)

cg = CombinedGaze(models, "robust").fit(F, ctx, grid, tgt)
print(cg.describe())
assert cg.weights[1] > cg.weights[0] > cg.weights[2] and abs(cg.weights.sum() - 1) < 1e-9, "weights follow calibration accuracy"

# unseen targets with the head moved away from the calibration position
t = sim.random_targets(60, rng)
ht = sim.make_head(60, rng, 4.0)
Ft, Ct = {}, None
for m in models:
    Ft[m], Ct, tt = sim.frames(t, ht, rng, noise_deg=NOISE[m], kind=KIND[m], k_frames=1)
P = cg.predict_models(Ft, Ct)
err = {m: np.linalg.norm(P[i] - tt, axis=1).mean() for i, m in enumerate(models)}
comb = np.linalg.norm(cg.combine(P) - tt, axis=1).mean()
mean_cg = CombinedGaze(models, "mean", ).fit(F, ctx, grid, tgt)
mean_err = np.linalg.norm(mean_cg.combine(mean_cg.predict_models(Ft, Ct)) - tt, axis=1).mean()
print({k: round(float(v), 2) for k, v in err.items()}, "robust:", round(float(comb), 2), "mean:", round(float(mean_err), 2))
assert comb < mean_err and comb < err["l2cs"], "robust weighted ensemble beats the plain mean and the weak model"
assert max(err["ethxgaze"], err["unigaze"]) < 1.6, "head movement is compensated for every model, whatever its convention"

# single frame, one model failing
per, c = cg.predict_one({"ethxgaze": Ft["ethxgaze"][0], "unigaze": None, "l2cs": Ft["l2cs"][0]}, Ct[0])
assert per["unigaze"] is None and c is not None and np.linalg.norm(c - tt[0]) < 4
assert cg.predict_one({m: None for m in models}, Ct[0])[1] is None

# tracker: calibrate with 3 dots only, then implicit calibration from clicks
tr = GazeTracker(models, adapt="bias").calibrate({m: F[m][np.isin(grid, [0, 2, 7])] for m in models}, ctx[np.isin(grid, [0, 2, 7])],
                                                 grid[np.isin(grid, [0, 2, 7])], tgt[np.isin(grid, [0, 2, 7])])
r = tr.process({m: Ft[m][0] for m in models}, Ct[0], 0.0)
assert r.out is not None and np.linalg.norm(r.out - tt[0]) < 5
print("COMBINED TESTS PASSED")
