"""Quick checks of the maths and the session parser:  python -m pytest -q tests"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gazecore.geometry import CONVENTIONS, Screen, angle_deg, angles_to_vector, fit_convention, vector_to_angles  # noqa: E402
from gazecore.session import Session  # noqa: E402

SCR = Screen(34.5, 19.4, 0.8)


def test_screen_camera_round_trip():
    pts = np.array([[0, 0], [17.25, 9.7], [34.5, 19.4]])
    assert np.allclose(SCR.from_camera(SCR.to_camera(pts)), pts)


def test_camera_is_above_screen_centre():
    top_centre = SCR.to_camera([[17.25, 0]])[0]
    assert np.allclose(top_centre, [0, 0.8, 0])


def test_ray_hits_the_target_it_was_aimed_at():
    eye = np.array([[3.0, -2.0, 58.0]])
    target = np.array([[10.0, 12.0]])
    assert np.allclose(SCR.intersect(eye, SCR.true_gaze(eye, target)), target)


def test_angle_conversion_round_trip():
    v = SCR.true_gaze(np.array([[0, 0, 60.0]]), np.array([[5.0, 15.0]]))
    assert angle_deg(angles_to_vector(vector_to_angles(v)), v)[0] < 1e-6


def test_convention_is_recovered():
    eye = np.tile([1.0, -1.0, 60.0], (50, 1))
    tgt = np.random.default_rng(0).uniform([0, 0], [34.5, 19.4], (50, 2))
    true = SCR.true_gaze(eye, tgt)
    py = vector_to_angles(true)
    for conv in CONVENTIONS:                       # write the angles in every convention, recover it
        swap, sx, sy = conv
        p, y = py[:, 0], py[:, 1]
        p2, y2 = (sy * -1) * p, (sx * -1) * y
        F = np.column_stack([y2, p2] if swap else [p2, y2])
        got, err = fit_convention(F, true)
        assert err < 1e-6 and got == conv


def test_visual_angle_one_cm_at_60cm():
    a = SCR.visual_angle_deg(np.array([[0, 0, 60.0]]) + SCR.to_camera([[17.25, 9.7]]) * [1, 1, 0],
                             np.array([[17.25, 9.7]]), np.array([[18.25, 9.7]]))
    assert abs(a[0] - np.degrees(np.arctan(1 / 60))) < 1e-3


def test_session_parser(tmp_path):
    d = tmp_path / "p01"
    d.mkdir()
    (d / "meta.json").write_text(json.dumps({"screen": {"w_px": 1000, "h_px": 500, "w_cm": 30, "h_cm": 15},
                                             "distance_cm": 60, "cam_above_cm": 1}))
    ev = [{"type": "dot_on", "dot": "calib_0", "phase": "calib", "block": 0, "x_px": 500, "y_px": 250, "vw": 1000, "vh": 500, "t": 10.0},
          {"type": "key", "dot": "calib_0", "correct": True, "t": 12.0},
          {"type": "dot_off", "dot": "calib_0", "valid": True, "t": 12.01},
          {"type": "dot_on", "dot": "val_0", "phase": "val", "block": 0, "x_px": 0, "y_px": 0, "vw": 1000, "vh": 500, "t": 72.0},
          {"type": "dot_off", "dot": "val_0", "valid": False, "t": 76.0}]
    (d / "events.jsonl").write_text("\n".join(json.dumps(e) for e in ev))
    s = Session(d)
    c, v = s.dots
    assert (c.x_cm, c.y_cm, c.valid) == (15.0, 7.5, True)
    assert np.allclose(c.window, (10.5, 11.9))
    assert v.valid is False and abs(v.t_from_calib_min - 1.0) < 0.01


def test_angle_correction_survives_head_movement():
    """A model with a fixed angle offset: after calibration, the error stays small when the head moves."""
    from gazecore.calibration import AngleCorrector
    rng = np.random.default_rng(1)
    dots = np.array([[x, y] for y in (2, 9.7, 17.4) for x in (3, 17.25, 31.5)])
    tgt = np.repeat(dots, 30, 0)
    groups = np.repeat(np.arange(9), 30)
    eye = np.tile([0.0, -3.0, 60.0], (len(tgt), 1)) + rng.normal(0, .2, (len(tgt), 3))
    offset = np.radians([2.0, -3.0])
    F = vector_to_angles(SCR.true_gaze(eye, tgt)) + offset
    cor = AngleCorrector(SCR, (False, -1, -1)).fit(F, eye, tgt, groups)
    eye2 = eye + [6.0, 3.0, -8.0]                                    # the person moves after calibration
    F2 = vector_to_angles(SCR.true_gaze(eye2, tgt)) + offset
    err = SCR.visual_angle_deg(eye2[0], cor.predict(F2, eye2), tgt)
    assert np.median(err) < 0.3
