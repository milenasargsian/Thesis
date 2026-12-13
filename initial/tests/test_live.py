"""live.py smoke test with a fake camera, fake extractors and no window: calibrate -> validate -> track with click feedback."""
import sys
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import Thesis.initial.tests.sim as sim  # noqa: E402
import Thesis.initial.live as live  # noqa: E402

rng = np.random.default_rng(0)
NOISE = {"ethxgaze": 0.8, "unigaze": 0.6}


class FakeCtx:                       # frame -> (features, context) produced by the physics simulator for the "current" target
    state = {"target": np.array([[17.0, 9.0]])}

    def __init__(self, img, bbs):
        t = FakeCtx.state["target"]
        h = sim.make_head(1, rng, 0.5)
        self.F = {}
        for m, n in NOISE.items():
            self.F[m], self.c, _ = sim.frames(t, h, rng, noise_deg=n, kind="ptgaze", k_frames=1)
        self.F = {m: v[0] for m, v in self.F.items()}

    def context_vector(self):
        return self.c[0]


class FakeExt:
    def __init__(self, m): self.m = m
    def extract(self, ctx): return ctx.F[self.m]
    def close(self): pass


def main():
    app = live.App.__new__(live.App)
    app.a = SimpleNamespace(combine="robust", adapt="bias", no_stabilize=False, out="/tmp/live_test_out", dist_cm=60, seed=0,
                            calib_dots=5, rounds=1, validate=3)
    app.sw, app.sh, app.w_cm, app.h_cm = 1920, 1080, sim.W, sim.H
    app.ext = {m: FakeExt(m) for m in NOISE}; app.models = list(NOISE); app.bbs = SimpleNamespace(close=lambda: None)
    app.clicks = deque()
    frame = np.zeros((10, 10, 3), np.uint8)
    app.read = lambda: frame
    n = {"k": 0}

    def fake_collect(plan, title):
        recs = []
        for u, v, g in plan:
            tgt = np.array([u * sim.W, v * sim.H]); FakeCtx.state["target"] = tgt[None]
            recs.append({"grid_id": g, "target_cm": tgt, "jpgs": [tgt.copy()] * 4})
        return recs
    app.collect = fake_collect

    def waitkey(_=1):
        n["k"] += 1
        FakeCtx.state["target"] = rng.uniform([2, 2], [sim.W - 2, sim.H - 2], (1, 2))
        if n["k"] % 7 == 0:
            app.clicks.append((960, 540, 0.0))
        return 27 if n["k"] > 40 else -1
    with mock.patch.object(live, "FrameContext", FakeCtx), mock.patch("cv2.imdecode", lambda j, *_: (FakeCtx.state.update(target=np.asarray(j)[None]), frame)[1]), \
         mock.patch("cv2.imshow"), mock.patch("cv2.waitKey", side_effect=waitkey):
        app.run()
    out = list(Path(app.a.out).glob("gaze_*.csv"))
    assert out and len(out[-1].read_text().splitlines()) > 20
    print("LIVE SMOKE TEST PASSED")


main()
