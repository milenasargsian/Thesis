"""Checks of the live demo's calibration logic (no camera, no model):  python -m pytest -q tests

A fake engine holds synthetic frames: true gaze angles + a fixed model offset + noise. The calibration pool
must (1) fit on the calibration dots and measure a small error on the held-out check dots, (2) use the
frames of the whole held fixation, and (3) on a recheck, show the drift first and remove most of it by
refitting with the new dots.
"""
import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip("cv2")
from gazecore.geometry import Screen, vector_to_angles  # noqa: E402
from apps.live.adaptive import CalibrationPool  # noqa: E402
from apps.live.engine import GazeEngine, OneEuro, Sample  # noqa: E402
from apps.live.engine import SETTLE_S  # noqa: E402

SCR = Screen(34.5, 19.4, 1.1)
W_PX, H_PX, FPS = 1536, 864, 15


def fake_engine():
    e = types.SimpleNamespace(screen=SCR, key="ethxgaze", distance_cm=60.0, smoother=OneEuro(), calib=None,
                              eye_scale=1.0, buffer=[])
    e.dot_samples = types.MethodType(GazeEngine.dot_samples, e)
    return e


def show_dots(e, pool, dots, phase, t0, offset_deg, rng, hold_s=1.0, key_after_s=1.0):
    """Adds the frames of each dot to the fake buffer and gives the dot to the pool, as the server does."""
    t, n = t0, []
    for i, (fx, fy) in enumerate(dots):
        tgt = np.array([fx * SCR.w_cm, fy * SCR.h_cm])
        t_on, t_off = t, t + key_after_s + hold_s                 # letter pressed after 1 s, dot held 1 s more
        for ts in np.arange(t_on, t_off, 1 / FPS):
            eye = np.array([0.0, -3.0, 60.0]) + rng.normal(0, 0.3, 3)
            F = vector_to_angles(SCR.true_gaze(eye[None], tgt[None]))[0] + np.radians(offset_deg) + rng.normal(0, 0.01, 2)
            e.buffer.append(Sample(ts, F, eye))
        d = {"dot": f"{phase}-{i}", "phase": phase, "valid": True, "t_on": t_on, "t_key": t_off,
             "x_px": fx * W_PX, "y_px": fy * H_PX, "vw": W_PX, "vh": H_PX}
        n.append(pool.collect(d))
        t = t_off + 0.5
    return t, n


CALIB = [(u, v) for v in (0.1, 0.5, 0.9) for u in (0.06, 0.28, 0.5, 0.72, 0.94)]
CHECK = [(0.17, 0.3), (0.83, 0.3), (0.5, 0.3), (0.39, 0.7), (0.61, 0.7)]
RECHECK = [(0.2, 0.2), (0.8, 0.2), (0.5, 0.5), (0.2, 0.8), (0.8, 0.8)]


def test_pool_fits_on_calibration_and_measures_on_check_dots():
    rng = np.random.default_rng(0)
    e = fake_engine()
    pool = CalibrationPool(e)
    t, n = show_dots(e, pool, CALIB, "calib", 0.0, (2.0, -3.0), rng)
    show_dots(e, pool, CHECK, "check", t, (2.0, -3.0), rng)
    # the window runs from 0.5 s after the dot appears to 0.1 s before it disappears: 1.4 s at 15 fps
    assert min(n) >= int((1.0 + 1.0 - SETTLE_S - 0.1) * FPS) - 1
    res = pool.fit({"calib"}, True)
    assert res["ok"] and res["n_dots"] == 15
    ev = pool.evaluate({"check"})
    assert ev["ok"] and ev["n_dots"] == 5 and ev["acc_deg"] < 0.5


def test_recheck_shows_drift_then_refit_reduces_it():
    rng = np.random.default_rng(1)
    e = fake_engine()
    pool = CalibrationPool(e)
    t, _ = show_dots(e, pool, CALIB, "calib", 0.0, (2.0, -3.0), rng)
    t, _ = show_dots(e, pool, CHECK, "check", t, (2.0, -3.0), rng)
    assert pool.fit({"calib", "check"}, True)["ok"]
    # the model's offset drifts by 1.5 degrees, then F3 shows 5 new dots
    show_dots(e, pool, RECHECK, "recheck1", t + 120, (3.5, -3.0), rng)
    before = pool.evaluate({"recheck1"})
    assert before["acc_deg"] > 1.0                         # the recheck sees the drift
    assert pool.fit({"calib", "check", "recheck1"}, False)["ok"]
    after = pool.evaluate({"recheck1"})
    assert after["acc_deg"] < before["acc_deg"]            # refitting with the new dots reduces it


def test_dot_without_frames_is_not_kept():
    e = fake_engine()
    pool = CalibrationPool(e)
    n = pool.collect({"dot": "x", "phase": "calib", "valid": True, "t_on": 0.0, "t_key": 2.0,
                      "x_px": 100, "y_px": 100, "vw": W_PX, "vh": H_PX})
    assert n == 0 and pool.points == []
    assert not pool.fit({"calib"}, True)["ok"]


def test_page_results_are_written_per_page(tmp_path):
    from apps.live import results
    page = {"name": "Laptops", "url": "/webapps/x/laptops.html", "page_w": 400, "page_h": 600, "vw": 400, "vh": 300,
            "elements": [{"x": 10, "y": 10, "w": 380, "h": 200, "tag": "div", "text": "card"},
                         {"x": 20, "y": 20, "w": 100, "h": 50, "tag": "div", "text": "price"},
                         {"x": 10, "y": 400, "w": 380, "h": 50, "tag": "table", "text": "specs"}],
            "points": [[50, 40, 0.2], [300, 150, 0.2], [200, 470, 0.1], [200, 580, 0.1]]}
    state = {"setup": {"w_px": 1536, "w_cm": 34.5}, "calibration": {"acc_cm": 1.4},
             "pages": {"/a": {**page, "name": "Home"}, "/b": page}}
    out = results.export(state, tmp_path)
    names = sorted(p.name for p in out.iterdir())
    assert "summary.csv" in names and "01_home.png" in names and "02_laptops.png" in names
    assert "02_laptops_elements.csv" in names and "02_laptops_points.csv" in names
    els = {r["text"]: r for r in results.element_times(page, snap_px=30)}
    assert els["price"]["seconds_inside"] == 0.2          # nested boxes: the smaller one gets the sample
    assert els["card"]["seconds"] == 0.2
    assert els["specs"]["seconds"] == 0.1 and "(no element)" in els   # 580 is 130 px below the table: no element
    img = results.render(page, None, 60)
    assert img.shape == (600, 400, 3)


def test_long_page_gets_relative_colours_and_parts(tmp_path):
    from apps.live import results
    page = {"name": "Long", "url": "/l.html", "page_w": 300, "page_h": 4000, "vh": 800, "elements": [],
            "points": [[150, 3500, 0.1], [150, 300, 0.05]]}
    out = results.export({"pages": {"/l": page}}, tmp_path)
    parts = sorted(p.name for p in out.glob("01_long_part*.png"))
    assert len(parts) == 3                                  # 4000 px in parts of 2 screens (1600 px)
    row = (out / "summary.csv").read_text(encoding="utf-8").splitlines()[1]
    assert ",relative,3," in row
    pale = results.render(page, None, 40, relative=False)
    dark = results.render(page, None, 40, relative=True)
    assert dark[3500, 150].sum() < pale[3500, 150].sum()   # the most-viewed spot is darker in relative colours
