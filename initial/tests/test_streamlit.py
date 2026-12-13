"""Streamlit app on synthetic sessions (Results tab end to end) + recorder unit tests.
Needs streamlit, streamlit-webrtc, streamlit-image-coordinates.     python tests/test_streamlit.py
"""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import Thesis.initial.tests.make_sessions as ms  # noqa: E402
from Thesis.initial.gazelab.data import load_dataset  # noqa: E402
from Thesis.initial.gazelab.session_io import FrameRing, SessionWriter, build_plan, draw_screen  # noqa: E402


def test_recorder(root: Path) -> None:
    plan = build_plan(2, 10, 1.0, 20)
    assert [p["phase"] for p in plan].count("calib") == 18 and sum(p["phase"] == "probe" for p in plan) == 3
    assert {p["grid_id"] for p in plan if p["phase"] == "calib"} == set(range(9))
    ring = FrameRing(seconds=1.0)
    img = (np.random.default_rng(0).random((48, 64, 3)) * 255).astype(np.uint8)
    for k in range(10):
        ring.push(img, t=100 + k * 0.1)
    assert len(ring.window(100.45, 101.0)) == 5 and ring.size == (64, 48)
    w = SessionWriter(root, {"interface": "streamlit", "participant": "x y!", "conditions": {}, "screen": {"w_cm": 28, "h_cm": 15.75, "dist_cm": 60}})
    for i, st_ in enumerate(plan[:3]):
        assert w.add_click(st_, {"u": .5, "v": .5, "off_px": 3}, ring.window(100.15, 100.95), 101.0 + i) == 8
    ds = load_dataset(w.dir)
    assert ds.interface == "streamlit" and len(ds.click_idx) == 24 and ds.screen_cm[0] == 28
    assert (ds.frame_dt_ms < 0).all() and draw_screen(320, 180, plan[0]).shape == (180, 320, 3)
    print("recorder OK")


def test_app(root: Path) -> None:
    os.environ["GAZE_APP_NO_CAMERA"] = "1"        # the WebRTC component needs a real browser; the Record tab is tested by hand
    from streamlit.testing.v1 import AppTest
    ms.make_sessions(root)
    at = AppTest.from_file(str(HERE.parent / "app_streamlit.py"), default_timeout=300)
    at.run()
    assert not at.exception, at.exception
    # results tab: point it at the synthetic sessions and run the comparison
    next(t for t in at.text_input if t.key == "rs_data").set_value(str(root))
    next(b for b in at.button if b.label == "Run comparison").click()
    at.run()
    assert not at.exception, at.exception
    md = " ".join(m.value for m in at.markdown)
    assert "Verdict" in md and "Best single model" in md, md[:300]
    assert len(at.dataframe) >= 1
    print("app OK")


if __name__ == "__main__":
    ms.use_ridge_for_eyetrax()
    with tempfile.TemporaryDirectory() as tmp:
        test_recorder(Path(tmp) / "rec")
        test_app(Path(tmp) / "sessions")
    print("STREAMLIT TESTS PASSED")
