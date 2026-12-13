"""Head movement, few-shot calibration and convention handling of the geometric calibrator (physics simulation).

    python tests/test_geometry.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import Thesis.initial.tests.sim as sim  # noqa: E402
from Thesis.initial.gazelab.calibrate import GeometricCalibrator, RidgeCalibrator  # noqa: E402

rng = np.random.default_rng(0)


def err(cal, F, ctx, t):
    return np.linalg.norm(cal.predict(F, ctx) - t, axis=1).mean()


def calib_data(ids, kind="ptgaze", spread=0.3, rounds=2, **kw):
    tg = np.tile(sim.grid_targets(ids), (rounds, 1))
    return sim.frames(tg, sim.make_head(len(tg), rng, spread), rng, kind=kind, **kw)


def test_data(spread, kind="ptgaze", n=120, **kw):
    tg = sim.random_targets(n, rng)
    return sim.frames(tg, sim.make_head(n, rng, spread), rng, kind=kind, k_frames=4, **kw)


# 1) head movement after calibration: geometric stays accurate, the plain angle regression does not
Fc, Cc, Tc = calib_data(range(9))                        # calibrated with a still head, 9 points
Ft, Ct, Tt = test_data(spread=4.0)                       # tested with the head moving ~4 cm
geo = GeometricCalibrator().fit(Fc, Tc, Cc)
rid = RidgeCalibrator().fit(Fc, Tc)
e_geo, e_rid = err(geo, Ft, Ct, Tt), np.linalg.norm(rid.predict(Ft) - Tt, axis=1).mean()
print(f"head moving 4 cm  | geometric {e_geo:.2f} cm | ridge {e_rid:.2f} cm | {geo.describe()}")
assert e_geo < 1.3 and e_rid > 2.0 * e_geo, "geometric calibrator must handle head movement far better"

# 2) few-shot: error vs number of calibration dots (still-head calibration, moving-head test)
res = {}
for k, ids in sim.__dict__.get("SUBSETS", {1: [4], 2: [0, 8], 3: [0, 2, 7], 5: [0, 2, 4, 6, 8], 9: list(range(9))}).items():
    F1, C1, T1 = calib_data(ids)
    res[k] = err(GeometricCalibrator().fit(F1, T1, C1), Ft, Ct, Tt)
print("geometric, error by #calibration dots:", {k: round(v, 2) for k, v in res.items()})
assert res[3] < 1.8 and res[5] < 1.6 and res[9] < 1.3, "few dots must already be accurate"
assert res[3] < 2.5 * res[9] + 0.5
ridge3 = np.linalg.norm(RidgeCalibrator().fit(*calib_data([0, 2, 7])[::2]).predict(Ft) - Tt, axis=1).mean()
assert res[3] < ridge3, "3-dot geometric must beat 3-dot ridge under head movement"
assert res[1] < 2.2, "one dot with the physical prior must already be usable"
# population prior: typical scale learned from OTHER sessions makes 1-2 dots accurate
pop = geo.coef[:, 0]                                    # scale found by an independent 9-dot calibration
F1, C1, T1 = calib_data([4])
e1_pop = err(GeometricCalibrator(prior_scale=pop).fit(F1, T1, C1), Ft, Ct, Tt)
F2, C2, T2 = calib_data([0, 8])
e2_pop = err(GeometricCalibrator(prior_scale=pop).fit(F2, T2, C2), Ft, Ct, Tt)
print(f"population prior scale={pop.round(2)} | 1 dot {e1_pop:.2f} cm | 2 dots {e2_pop:.2f} cm")
assert e1_pop < 1.3 and e1_pop < res[1], "population prior must improve the 1-dot case"
assert e2_pop <= res[2] + 0.2

# 3) other model conventions (swapped axes, flipped signs, degrees) are found from the data
Fl, Cl, Tl = calib_data([0, 2, 4, 6, 8], kind="l2cs_like")
Flt, Clt, Tlt = test_data(spread=3.0, kind="l2cs_like")
geo_l = GeometricCalibrator(hint=(True, -1, -1)).fit(Fl, Tl, Cl)             # hint may even be wrong
geo_wrong = GeometricCalibrator(hint=(False, -1, -1)).fit(Fl, Tl, Cl)       # completely wrong hint
print(f"l2cs-like convention | right hint {err(geo_l, Flt, Clt, Tlt):.2f} cm | wrong hint {err(geo_wrong, Flt, Clt, Tlt):.2f} cm | {geo_wrong.describe()}")
assert err(geo_l, Flt, Clt, Tlt) < 1.6 and err(geo_wrong, Flt, Clt, Tlt) < 1.6, "data must override a wrong convention hint"
assert geo_wrong.deg and geo_wrong.cfg[0], "degrees and axis swap must be detected"

# 4) robustness: 15 % garbage frames in the calibration data
Fg, Cg, Tg = calib_data(range(9))
bad = rng.random(len(Fg)) < 0.15
Fg = Fg.copy(); Fg[bad] += rng.normal(0, 0.35, (bad.sum(), 2))
e_rob = err(GeometricCalibrator().fit(Fg, Tg, Cg), Ft, Ct, Tt)
e_non = err(GeometricCalibrator(robust=False).fit(Fg, Tg, Cg), Ft, Ct, Tt)
print(f"15% outlier frames | robust {e_rob:.2f} cm | non-robust {e_non:.2f} cm")
assert e_rob <= e_non + 0.05 and e_rob < 1.6

# 5) missing data: NaN angles or missing head position give NaN, not garbage
Fn, Cn = Ft[:3].copy(), Ct[:3].copy()
Fn[0] = np.nan; Cn[1, 3:6] = np.nan
out = geo.predict(Fn, Cn)
assert np.isnan(out[0]).all() and np.isnan(out[1]).all() and np.isfinite(out[2]).all()
print("GEOMETRY TESTS PASSED")
