"""Loading recorded sessions (from collect.py or the Streamlit app) and their extracted features."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Per-frame context from the shared face pipeline. Head position is in the camera frame, in cm.
CTX_COLS = ["head_rx", "head_ry", "head_rz", "head_x_cm", "head_y_cm", "head_z_cm", "brightness"]
HEAD_POS = slice(3, 6)
N_CTX = len(CTX_COLS)
# Calibration-dot subsets by grid id (row-major 3x3 grid; 4 = centre). Used for the "how few points" study.
CALIB_SUBSETS = {1: [4], 2: [0, 8], 3: [0, 2, 7], 5: [0, 2, 4, 6, 8], 9: list(range(9))}
PHASES = ("calib", "test", "probe")      # probe = timed dots during a long session (drift study)


@dataclass
class Dataset:
    """One session, one row per webcam frame."""
    sid: str
    meta: dict
    click_idx: np.ndarray
    phase: np.ndarray                 # 'calib' / 'test' / 'probe'
    grid_id: np.ndarray               # 0..8 for calibration dots, -1 otherwise
    target_cm: np.ndarray             # (N,2) true dot position on the screen
    t_s: np.ndarray                   # (N,) seconds since the first click of the session
    ctx: np.ndarray                   # (N,7) head pose / head position (cm) / brightness
    off_px: np.ndarray                # (N,) distance between click and dot centre (px), NaN if unknown
    F: dict[str, np.ndarray] = field(default_factory=dict)       # model -> (N,d) raw features
    ms: dict[str, np.ndarray] = field(default_factory=dict)      # model -> (N,) ms per frame
    per_click_only: set[str] = field(default_factory=set)        # models without per-frame output
    frame_dt_ms: np.ndarray = field(default_factory=lambda: np.zeros(0))   # (N,) frame time relative to click

    @property
    def dist_cm(self) -> float:
        return float(self.meta["screen"]["dist_cm"])

    @property
    def screen_cm(self) -> tuple[float, float]:
        return float(self.meta["screen"]["w_cm"]), float(self.meta["screen"]["h_cm"])

    @property
    def conditions(self) -> dict:
        return self.meta.get("conditions", {})

    @property
    def interface(self) -> str:
        return str(self.meta.get("interface", "html"))

    def rows(self, phase=None, grids=None) -> np.ndarray:
        """Boolean mask of frames; phase may be one name or a tuple of names."""
        if phase is None:
            m = np.ones(len(self.click_idx), bool)
        elif isinstance(phase, (tuple, list, set)):
            m = np.isin(self.phase, list(phase))
        else:
            m = self.phase == phase
        if grids is not None:
            m &= np.isin(self.grid_id, list(grids))
        return m


def frame_table(session_dir: Path) -> list[dict]:
    """Every saved frame of a session in a fixed order (the feature cache follows this order)."""
    rows = []
    for line in (session_dir / "clicks.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        c = json.loads(line)
        for k, fr in enumerate(c.get("frames", [])):
            rows.append({"click": c, "k": k, "file": session_dir / "frames" / fr["file"], "dt_ms": fr["dt_ms"]})
    return rows


def load_dataset(session_dir: str | Path, models: list[str] | None = None) -> Dataset:
    session_dir = Path(session_dir)
    meta = json.loads((session_dir / "meta.json").read_text())
    table = frame_table(session_dir)
    w_cm, h_cm = meta["screen"]["w_cm"], meta["screen"]["h_cm"]
    clicks = [r["click"] for r in table]
    t_all = [c["t_ms"] for c in clicks if c.get("t_ms") is not None]
    t0 = min(t_all) if t_all else 0
    ds = Dataset(
        sid=session_dir.name, meta=meta,
        click_idx=np.array([c["idx"] for c in clicks]),
        phase=np.array([c["phase"] for c in clicks]),
        grid_id=np.array([c.get("grid_id", -1) for c in clicks]),
        target_cm=np.array([[c["target"]["u"] * w_cm, c["target"]["v"] * h_cm] for c in clicks]).reshape(-1, 2),
        t_s=np.array([(c["t_ms"] - t0) / 1000 if c.get("t_ms") is not None else c["idx"] * 3.0 for c in clicks]),
        ctx=np.full((len(table), N_CTX), np.nan),
        off_px=np.array([c.get("click", {}).get("off_px", np.nan) if isinstance(c.get("click"), dict) else np.nan for c in clicks]),
        frame_dt_ms=np.array([r["dt_ms"] for r in table], float),
    )
    feat = session_dir / "features.npz"
    if feat.exists():
        z = np.load(feat)
        if len(z["click_idx"]) != len(table):
            raise RuntimeError(f"{feat} does not match the frames on disk; re-run extract with --force")
        if z["ctx"].shape[1] != N_CTX:
            raise RuntimeError(f"{feat} was made by an older version (ctx has {z['ctx'].shape[1]} columns); re-run extract.py --force")
        ds.ctx = z["ctx"]
        for key in z.files:
            if key.startswith("F_") and (models is None or key[2:] in models):
                ds.F[key[2:]] = z[key]
                ds.ms[key[2:]] = z["ms_" + key[2:]]
    # WebGazer runs in the browser: one prediction per click, copied to every frame of that click
    if (models is None or "webgazer" in models) and any(c.get("webgazer") for c in clicks):
        wg = np.full((len(table), 2), np.nan)
        for i, c in enumerate(clicks):
            if c.get("webgazer"):
                wg[i] = [c["webgazer"]["x"] / c["viewport"]["w"] * w_cm, c["webgazer"]["y"] / c["viewport"]["h"] * h_cm]
        ds.F["webgazer"], ds.ms["webgazer"] = wg, np.full(len(table), np.nan)
        ds.per_click_only.add("webgazer")
    return ds


def load_all(root: str | Path, models: list[str] | None = None) -> list[Dataset]:
    out = []
    root = Path(root)
    if not root.exists():
        return out
    for d in sorted(root.iterdir()):
        if (d / "clicks.jsonl").exists():
            out.append(load_dataset(d, models))
    return out


def click_aggregate(P: np.ndarray, click_idx: np.ndarray):
    """Per-click median of per-frame positions and jitter (RMS deviation around the median, cm).

    Returns (clicks, median (C,2), jitter (C,), n_valid (C,))."""
    clicks = np.unique(click_idx)
    med = np.full((len(clicks), 2), np.nan)
    jit = np.full(len(clicks), np.nan)
    nv = np.zeros(len(clicks), int)
    for i, c in enumerate(clicks):
        p = P[click_idx == c]
        p = p[np.isfinite(p).all(1)]
        nv[i] = len(p)
        if len(p):
            med[i] = np.median(p, axis=0)
            jit[i] = np.sqrt(np.mean(np.sum((p - med[i]) ** 2, axis=1)))
    return clicks, med, jit, nv
