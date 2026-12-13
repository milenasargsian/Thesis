"""Synthetic sessions in the real on-disk format (meta.json, clicks.jsonl, features.npz) for tests and demos.

Physics: eye + screen geometry (sim.py), head movement after calibration, slow common-mode drift of all models
during the long-session probes, per-condition weaknesses (mpiifacegaze under glasses, l2cs in dim light),
an EyeTrax-like model that works directly in screen space and ignores head position, WebGazer-like
per-click screen output. No webcam frames are written (the analysis never opens them).

    python tests/make_sessions.py data_demo     # writes 6 demo sessions
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import Thesis.initial.tests.sim as sim  # noqa: E402

NOISE = {"unigaze": 0.7, "ethxgaze": 0.9, "l2cs": 1.1, "mpiifacegaze": 1.3}
KIND = {"unigaze": "ptgaze", "ethxgaze": "ptgaze", "mpiifacegaze": "ptgaze", "l2cs": "l2cs_like"}
SESSIONS = [  # participant, lighting, glasses, head, interface
    ("p1", "normal", "no", "still", "html"), ("p1", "dim", "no", "still", "html"),
    ("p2", "normal", "yes", "moving", "html"), ("p2", "bright", "no", "moving", "html"),
    ("p3", "normal", "no", "moving", "streamlit"), ("p3", "dim", "yes", "still", "streamlit"),
]


def make_session(root: Path, name: str, rng, lighting, glasses, head, interface, probes_min=8, probe_every_s=20,
                 participant="p1") -> None:
    d = root / name
    (d / "frames").mkdir(parents=True)
    meta = {"session": name, "participant": participant, "interface": interface,
            "conditions": {"lighting": lighting, "glasses": glasses, "head": head},
            "screen": {"w_cm": sim.W, "h_cm": sim.H, "dist_cm": 60.0}}
    (d / "meta.json").write_text(json.dumps(meta))
    spread = 4.0 if head == "moving" else 0.4
    light_mult = {"bright": 0.8, "normal": 1.0, "dim": 1.5}[lighting]
    iface_mult = 1.15 if interface == "streamlit" else 1.0

    plan = []                                     # (phase, grid_id, target_cm, t_s)
    t = 5.0
    for _ in range(2):
        for g in rng.permutation(9):
            plan.append(("calib", int(g), sim.grid_targets([g])[0], t)); t += 2.5
    for tg in sim.random_targets(20, rng):
        plan.append(("test", -1, tg, t)); t += 2.5
    n_probe = int(probes_min * 60 / probe_every_s)
    t += 10
    for tg in sim.random_targets(n_probe, rng):
        plan.append(("probe", -1, tg, t)); t += probe_every_s

    K = 8
    lines, ctx_rows, F = [], [], {m: [] for m in list(NOISE) + ["eyetrax"]}
    wg_all = []
    shift = np.zeros(3)
    for i, (phase, gid, tg, ts) in enumerate(plan):
        t_probe_min = (ts - plan[-n_probe][3]) / 60 if phase == "probe" else 0.0
        h_sp = 0.3 if phase == "calib" else spread
        head_c = sim.make_head(1, rng, h_sp)[0]
        if phase == "probe" and head == "moving":              # posture drifts during the long session
            shift = np.array([0.6, 0.25, -0.7]) * t_probe_min
        head_c = head_c + shift
        drift = np.radians(np.array([0.10, 0.22]) * t_probe_min + rng.normal(0, 0.05, 2)) if phase == "probe" else np.zeros(2)
        lines.append(json.dumps({
            "idx": i, "phase": phase, "grid_id": gid, "target": {"u": tg[0] / sim.W, "v": tg[1] / sim.H},
            "click": {"u": tg[0] / sim.W, "v": tg[1] / sim.H, "off_px": float(abs(rng.normal(12 if interface == "streamlit" else 6, 4)))},
            "viewport": {"w": 1920, "h": 1080}, "t_ms": int(1_000_000 + ts * 1000),
            "frames": [{"file": f"{i:04d}_{k:02d}.jpg", "dt_ms": -600 + 100 * k} for k in range(K)],
            "webgazer": None}))
        T = np.tile(tg, (K, 1)); Hh = np.tile(head_c, (K, 1))
        pitch, yaw = sim.gaze_angles(T, Hh)
        meas = Hh * 0.85 + rng.normal(0, 0.4, Hh.shape)
        ctx_rows.append(np.column_stack([np.zeros((K, 3)), meas, np.full(K, {"bright": .8, "normal": .6, "dim": .3}[lighting])]))
        for m, base in NOISE.items():
            mult = base * light_mult * iface_mult
            if m == "mpiifacegaze" and glasses == "yes":
                mult *= 2.0
            if m == "l2cs" and lighting == "dim":
                mult *= 2.0
            n = np.radians(mult)
            ang = sim.convention(pitch + drift[0] + rng.normal(0, n, K), yaw + drift[1] + rng.normal(0, n, K), KIND[m])
            ang[rng.random(K) < 0.03] = np.nan                  # lost frames
            F[m].append(ang)
        # EyeTrax-like: landmark features, linear in the target, shifted by head position, no head compensation
        fe = np.column_stack([(T[:, 0] - sim.W / 2) / sim.W + 0.012 * (Hh[:, 0] - 0) + 0.02 * drift[1] * 0 ,
                              (T[:, 1] - sim.H / 2) / sim.H + 0.020 * (Hh[:, 1] + 4)]) + rng.normal(0, 0.035 * light_mult * iface_mult, (K, 2))
        fe += np.array([drift[1] * 1.5, drift[0] * 1.5])
        F["eyetrax"].append(fe)
        wg = tg + rng.normal(0, 2.6 * iface_mult, 2) + 0.6 * head_c[:2] * np.array([1, 1]) + np.degrees(drift)[::-1] * 0.5
        wg_all.append(wg)
    # WebGazer output per click (px of the 1920x1080 viewport)
    recs = [json.loads(l) for l in lines]
    for r, wg in zip(recs, wg_all):
        r["webgazer"] = {"x": float(wg[0] / sim.W * 1920), "y": float(wg[1] / sim.H * 1080), "n": 5}
    (d / "clicks.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    z = {"click_idx": np.repeat(np.arange(len(plan)), K), "frame_k": np.tile(np.arange(K), len(plan)),
         "ctx": np.concatenate(ctx_rows)}
    for m in F:
        z[f"F_{m}"] = np.concatenate(F[m])
        z[f"ms_{m}"] = np.full(len(z["click_idx"]), {"unigaze": 38.0, "ethxgaze": 22.0, "l2cs": 55.0, "mpiifacegaze": 25.0, "eyetrax": 6.0}[m])
    np.savez(d / "features.npz", **z)


def make_sessions(root, seed: int = 0, sessions=SESSIONS) -> list[str]:
    root = Path(root)
    rng = np.random.default_rng(seed)
    out = []
    for i, (p, li, gl, he, itf) in enumerate(sessions):
        name = f"{p}_{li}_{gl}_{he}_{i}"
        make_session(root, name, rng, li, gl, he, itf, participant=p)
        out.append(name)
    return out


def use_ridge_for_eyetrax() -> None:
    """EyeTrax is not installed in the test environment: use a ridge head on its (simulated) features instead."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from Thesis.initial.gazelab import models
    from Thesis.initial.gazelab.calibrate import RidgeCalibrator
    models.CALIBRATOR_OVERRIDES["eyetrax"] = lambda: RidgeCalibrator()


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "data_demo")
    out.mkdir(exist_ok=True)
    print("\n".join(make_sessions(out)))
