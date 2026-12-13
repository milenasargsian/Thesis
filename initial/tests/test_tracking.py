"""Long-session simulation: calibration drift, posture change, blinks, outlier spikes.

    python tests/test_tracking.py

10 minutes at 10 fps. Models drift slowly away from their calibration, the user moves their head by ~12 cm half
way through, 3 % of frames are missing and 1 % are wild outliers. The user clicks on what they look at every 20 s.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import Thesis.initial.tests.sim as sim  # noqa: E402
from Thesis.initial.gazelab.filters import GazeStabilizer, detect_fixations  # noqa: E402
from Thesis.initial.gazelab.tracker import GazeTracker  # noqa: E402

FPS, DUR = 10, 600
NOISE_DEG = {"ethxgaze": 0.5, "unigaze": 0.7, "mpiifacegaze": 1.0, "l2cs": 1.6}
MODELS = list(NOISE_DEG)


def build(seed=0):
    rng = np.random.default_rng(seed)
    n = FPS * DUR
    t = np.arange(n) / FPS
    # fixation schedule
    tgt = np.zeros((n, 2)); fix_id = np.zeros(n, int); i = k = 0
    while i < n:
        L = int(rng.uniform(0.5, 1.5) * FPS)
        tgt[i:i + L] = sim.random_targets(1, rng)[0]; fix_id[i:i + L] = k; i += L; k += 1
    # head: slow random walk + a posture step at 300 s
    head = np.array([0.0, -4.0, 60.0]) + np.cumsum(rng.normal(0, 0.04, (n, 3)), axis=0)
    head[t >= 300] += np.array([8.0, 3.0, -9.0])      # leaning/shifting in the chair: ~12 cm
    pitch, yaw = sim.gaze_angles(tgt, head)
    meas = head * 0.85 + rng.normal(0, 0.4, head.shape)
    common = np.column_stack([np.linspace(0, 0.9, n), np.linspace(0, 1.3, n)])          # deg of slow common-mode drift
    common += np.cumsum(rng.normal(0, 0.01, (n, 2)), axis=0)
    feats = {}
    for m, nd in NOISE_DEG.items():
        indep = np.cumsum(rng.normal(0, 0.004, (n, 2)), axis=0)
        ang = np.column_stack([pitch, yaw]) + np.radians(common + indep) + rng.normal(0, np.radians(nd), (n, 2))
        spike = rng.random(n) < 0.01
        ang[spike] += rng.normal(0, np.radians(25), (spike.sum(), 2))
        ang[rng.random(n) < 0.03] = np.nan                                              # blink / face lost
        feats[m] = ang
    ctx = np.column_stack([np.zeros((n, 3)), meas, np.full(n, 0.6)])
    return rng, t, tgt, fix_id, feats, ctx


def calibration_frames(rng):
    ids = [0, 2, 4, 6, 8] * 2
    targets = sim.grid_targets(ids)
    out = {}
    base = np.tile(np.array([0.0, -4.0, 60.0]), (len(ids), 1))
    F_all, ctx = {}, None
    for m, nd in NOISE_DEG.items():
        F, c, T = sim.frames(targets, base, rng, noise_deg=nd, k_frames=8)
        F_all[m] = F; ctx = c
    grid = np.repeat(np.array(ids), 8)
    return F_all, ctx, grid, T


def run(adapt, stabilize, seed=0):
    rng, t, tgt, fix_id, feats, ctx = build(seed)
    Fc, Cc, grid, Tc = calibration_frames(np.random.default_rng(99))
    tr = GazeTracker(MODELS, kind="geometric", combine="robust", adapt=adapt, stabilize=stabilize).calibrate(Fc, Cc, grid, Tc)
    outs = np.full((len(t), 2), np.nan); moved = np.zeros(len(t), bool); last_click = -1e9
    ends = {f: np.where(fix_id == f)[0][-1] for f in np.unique(fix_id)}
    for i in range(len(t)):
        r = tr.process({m: (None if np.isnan(feats[m][i]).any() else feats[m][i]) for m in MODELS}, ctx[i], t[i])
        if r.out is not None:
            outs[i] = r.out
        moved[i] = r.posture.get("moved", False)
        if i == ends[fix_id[i]] and t[i] - last_click >= 20 and (fix_id == fix_id[i]).sum() >= 8:
            tr.feedback(tgt[i], t[i]); last_click = t[i]
    return t, tgt, fix_id, outs, moved


def stats(t, tgt, fix_id, outs, lo, hi):
    sel = (t >= lo) & (t < hi) & np.isfinite(outs).all(1)
    err = np.linalg.norm(outs[sel] - tgt[sel], axis=1)
    jit = []
    for f in np.unique(fix_id[sel]):
        p = outs[sel][fix_id[sel] == f]
        if len(p) >= 5:
            jit.append(np.sqrt(np.mean(np.sum((p - np.median(p, 0)) ** 2, axis=1))))
    return err.mean(), np.mean(jit), (err > 8).mean()


res = {}
for name, (ad, st) in {"static": ("none", False), "adapt": ("bias", False), "adapt+stabilise": ("bias", True)}.items():
    t, tgt, fix_id, outs, moved = run(ad, st)
    res[name] = {"first_min": stats(t, tgt, fix_id, outs, 0, 60), "last_3_min": stats(t, tgt, fix_id, outs, 420, 600)}
    res[name]["moved"] = moved
    print(f"{name:18s} first min: err {res[name]['first_min'][0]:.2f} cm | last 3 min: err {res[name]['last_3_min'][0]:.2f} cm "
          f"jitter {res[name]['last_3_min'][1]:.2f} cm  frames>8cm {100 * res[name]['last_3_min'][2]:.1f}%")

s, a, f = res["static"], res["adapt"], res["adapt+stabilise"]
assert s["last_3_min"][0] > s["first_min"][0] + 0.7, "the simulation must show drift for the static calibration"
assert a["last_3_min"][0] < 0.65 * s["last_3_min"][0], "online adaptation must remove most of the drift"
assert f["last_3_min"][1] < 0.7 * a["last_3_min"][1], "stabiliser must cut jitter by >30%"
assert f["last_3_min"][0] < a["last_3_min"][0] + 0.35, "stabiliser must not cost much accuracy"
assert f["last_3_min"][2] <= a["last_3_min"][2] + 1e-9 and f["last_3_min"][2] < 0.005, "wild frames must stay rare (robust ensemble + gate)"
mv = res["adapt"]["moved"]
assert not mv[t < 290].any() and mv[(t > 310) & (t < 590)].mean() > 0.9, "posture monitor must flag the head shift"

# stabiliser unit behaviour
st = GazeStabilizer(); rng = np.random.default_rng(1); out = []
for i in range(60):
    p = np.array([10.0, 10.0]) + rng.normal(0, 1.2, 2)
    if i == 30: p = np.array([40.0, -9.0])                  # single wild frame
    out.append(st.update(None if i in (40, 41) else p, i / 30))
out = np.array([o for o in out if o is not None])
assert np.abs(out[:, 0] - 10).max() < 3 and np.abs(out[:, 1] - 10).max() < 3, "spike must be ignored"
assert out[10:].std(0).max() < 0.6, "fixation jitter must be strongly reduced"
st = GazeStabilizer(); [st.update(np.array([5.0, 5.0]) + rng.normal(0, .5, 2), i / 30) for i in range(20)]
moved = [st.update(np.array([30.0, 15.0]) + rng.normal(0, .5, 2), (20 + i) / 30) for i in range(12)]
assert np.linalg.norm(moved[-1] - [30, 15]) < 2.0, "a real saccade must be followed within ~0.4 s"
assert st.update(None, 3.0) is None, "after the hold time a missing frame yields None"

# fixation detection
pts = np.vstack([np.tile([5, 5], (15, 1)) + rng.normal(0, .15, (15, 2)), np.tile([25, 10], (20, 1)) + rng.normal(0, .15, (20, 2))])
fx = detect_fixations(pts, np.arange(35) / 30)
assert len(fx) == 2 and np.linalg.norm(fx[0][2] - [5, 5]) < .3 and np.linalg.norm(fx[1][2] - [25, 10]) < .3
print("TRACKING TESTS PASSED")
