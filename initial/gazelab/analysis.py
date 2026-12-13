"""All studies of the thesis in one place; used by evaluate.py (CLI) and app_streamlit.py (dashboard).

Per session the protocol is: calibrate on calibration clicks only, score on test/probe clicks only.
Ensemble weights use only the calibration clicks of the session (leave-one-dot-out CV); the stacking ensemble is
trained on *other* sessions (leave-one-session-out). The population prior of the few-shot calibrator also comes
from other sessions only. Nothing is ever scored on data it learned from.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .adapt import OnlineAdapter
from .calibrate import cv_predict
from .data import CALIB_SUBSETS, HEAD_POS, N_CTX, Dataset, click_aggregate
from .ensemble import Stacker, combine_mean, combine_robust, combine_weighted, inverse_error_weights
from .filters import GazeStabilizer
from .models import MODEL_LABELS, make_calibrator

ENSEMBLES = ["ens_mean", "ens_weighted", "ens_robust", "ens_stack"]
LABELS = {**MODEL_LABELS, "ens_mean": "Ensemble: mean", "ens_weighted": "Ensemble: weighted (CV)",
          "ens_robust": "Ensemble: weighted + outlier rejection", "ens_stack": "Ensemble: stacking (condition-aware)"}
KIND_LABELS = {"ridge": "Angle regression (baseline)", "geometric": "Head-aware geometric",
               "geometric_pop": "Head-aware geometric + population prior"}
HEAD_BINS = [(0, 2, "0-2 cm"), (2, 4, "2-4 cm"), (4, 7, "4-7 cm"), (7, 1e9, ">7 cm")]


# ----------------------------------------------------------------------------- calibration of one session
def session_scales(datasets: list[Dataset], models: list[str]) -> dict:
    """Scale (ax, ay) of a full 9-dot geometric calibration per (session, model): the raw material of the population prior."""
    out = {}
    for d in datasets:
        rows = d.rows("calib")
        for m in models:
            if m in ("webgazer", "eyetrax") or m not in d.F:
                continue
            try:
                cal = make_calibrator(m, "geometric", d.screen_cm).fit(d.F[m][rows], d.target_cm[rows], d.ctx[rows])
                out[(d.sid, m)] = cal.coef[:, 0].copy()
            except ValueError:
                pass
    return out


def population_prior(scales: dict, sid: str, models: list[str]) -> dict:
    """Median scale over the OTHER sessions, per model (1.0 if there are none)."""
    prior = {}
    for m in models:
        v = [s for (k, mm), s in scales.items() if mm == m and k != sid]
        prior[m] = np.median(np.array(v), axis=0) if v else np.ones(2)
    return prior


def calibrate_session(ds: Dataset, models: list[str], kind: str = "geometric", grids=None, prior: dict | None = None):
    """Per-frame calibrated positions P (M,N,2) and calibration CV RMSE (M,) in cm."""
    rows = ds.rows("calib", grids)
    Y, ctx = ds.target_cm[rows], ds.ctx[rows]
    kind_eff = "geometric" if kind.startswith("geometric") else "ridge"
    P = np.full((len(models), len(ds.click_idx), 2), np.nan)
    rmse = np.full(len(models), np.nan)
    for i, m in enumerate(models):
        ps = (prior or {}).get(m, 1.0) if kind == "geometric_pop" else 1.0
        mk = lambda m=m, ps=ps: make_calibrator(m, kind_eff, ds.screen_cm, ps)   # noqa: E731
        F = ds.F[m]
        try:
            P[i] = mk().fit(F[rows], Y, ctx).predict(F, ds.ctx)
        except ValueError:
            continue
        cvp = cv_predict(mk, F[rows], Y, ds.grid_id[rows], ctx)
        e = np.linalg.norm(cvp - Y, axis=1)
        rmse[i] = np.sqrt(np.nanmean(e ** 2)) if np.isfinite(e).any() else np.nan
    return P, rmse


def session_methods(models: list[str], P: np.ndarray, rmse: np.ndarray) -> dict:
    """Per-frame predictions of every single model and of the frame-level ensembles."""
    out = {m: P[i] for i, m in enumerate(models)}
    out["ens_mean"] = combine_mean(P)
    # weights need a CV error for every usable model; with too few dots (1-3) CV cannot be computed -> equal weights
    usable = np.isfinite(P).any(axis=(1, 2))
    w = inverse_error_weights(rmse) if np.isfinite(rmse[usable]).all() else np.ones(len(models)) / len(models)
    out["ens_weighted"] = combine_weighted(P, w)
    out["ens_robust"] = combine_robust(P, w)
    return out


# ----------------------------------------------------------------------------- per-click tables
def _head_disp(ds: Dataset, rows_click: np.ndarray, ref: np.ndarray) -> float:
    h = ds.ctx[rows_click][:, HEAD_POS]
    h = h[np.isfinite(h).all(1)]
    return float(np.linalg.norm(np.median(h, axis=0) - ref)) if len(h) and np.isfinite(ref).all() else np.nan


def click_table(ds: Dataset, method: str, pred: np.ndarray, phases=("test",), grids=None, per_click_only=False) -> pd.DataFrame:
    sel = ds.rows(phases)
    ids = ds.click_idx[sel]
    clicks, med, jit, nv = click_aggregate(pred[sel], ids)
    ref = np.nanmedian(ds.ctx[ds.rows("calib", grids)][:, HEAD_POS], axis=0) if ds.rows("calib", grids).any() else np.full(3, np.nan)
    first = {c: np.where(sel & (ds.click_idx == c))[0] for c in clicks}
    tgt = np.array([ds.target_cm[first[c][0]] for c in clicks]).reshape(-1, 2)
    err = np.linalg.norm(med - tgt, axis=1)
    return pd.DataFrame({
        "session": ds.sid, "click": clicks, "method": method, "phase": [ds.phase[first[c][0]] for c in clicks],
        "t_min": [ds.t_s[first[c][0]] / 60 for c in clicks], "err_cm": err,
        "err_deg": np.degrees(np.arctan2(err, ds.dist_cm)),
        "jitter_cm": np.nan if per_click_only else jit, "valid_frames": nv, "frames": [len(first[c]) for c in clicks],
        "head_disp_cm": [_head_disp(ds, first[c], ref) for c in clicks],
        "tx": tgt[:, 0], "ty": tgt[:, 1], "px": med[:, 0], "py": med[:, 1], "interface": ds.interface,
        **{f"cond_{k}": v for k, v in ds.conditions.items()},
    })


def click_level_inputs(ds: Dataset, P: np.ndarray, phases=("test",)):
    """Click-level model positions (M,C,2), context (C,7), targets (C,2) and click ids for the chosen phases."""
    sel = ds.rows(phases)
    ids = ds.click_idx[sel]
    clicks = np.unique(ids)
    Pc = np.stack([click_aggregate(P[i][sel], ids)[1] for i in range(P.shape[0])])
    ctx_sel, tgt_sel = ds.ctx[sel], ds.target_cm[sel]
    ctx = np.full((len(clicks), N_CTX), np.nan)
    for j, c in enumerate(clicks):
        v = ctx_sel[ids == c]
        v = v[np.isfinite(v).all(1)]
        if len(v):
            ctx[j] = np.median(v, axis=0)
    tgt = np.array([tgt_sel[ids == c][0] for c in clicks]).reshape(-1, 2)
    return clicks, Pc, ctx, tgt


def run_study(datasets: list[Dataset], models: list[str], kind: str = "geometric", grids=None, with_stack: bool = True,
              phases=("test", "probe"), scales: dict | None = None) -> pd.DataFrame:
    """Per-click error table for singles and ensembles. `phases` = which clicks are scored."""
    if kind == "geometric_pop" and scales is None:
        scales = session_scales(datasets, models)
    cal = {d.sid: calibrate_session(d, models, kind, grids, population_prior(scales, d.sid, models) if kind == "geometric_pop" else None)
           for d in datasets}
    frames = []
    for d in datasets:
        P, rmse = cal[d.sid]
        for name, pred in session_methods(models, P, rmse).items():
            frames.append(click_table(d, name, pred, phases, grids, per_click_only=(name in d.per_click_only)))
    if with_stack and len(datasets) >= 2:
        for d in datasets:
            tr = [click_level_inputs(o, cal[o.sid][0], ("test", "probe")) for o in datasets if o.sid != d.sid]
            Pt, Ct, Yt = (np.concatenate([t[1] for t in tr], axis=1), np.concatenate([t[2] for t in tr]),
                          np.concatenate([t[3] for t in tr]))
            if len(Yt) < 20:
                continue
            stk = Stacker().fit(Pt, Ct, Yt)
            clicks, Pc, ctx, tgt = click_level_inputs(d, cal[d.sid][0], phases)
            pred = stk.predict(Pc, ctx)
            base = click_table(d, "ens_stack", np.full((len(d.click_idx), 2), np.nan), phases, grids)
            ok = base["click"].isin(clicks).to_numpy()
            err = np.linalg.norm(pred - tgt, axis=1)
            base = base[ok].copy()
            base["err_cm"], base["err_deg"] = err, np.degrees(np.arctan2(err, d.dist_cm))
            base["px"], base["py"], base["jitter_cm"] = pred[:, 0], pred[:, 1], np.nan
            base["valid_frames"] = np.where(np.isfinite(pred).all(1), base["frames"], 0)   # stacking works per click
            frames.append(base)
    return pd.concat(frames, ignore_index=True)


# ----------------------------------------------------------------------------- summary statistics
def bootstrap_ci(x: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return (np.nan, np.nan)
    means = np.random.default_rng(seed).choice(x, size=(n, len(x))).mean(1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def summarise(tab: pd.DataFrame, datasets: list[Dataset], models: list[str]) -> pd.DataFrame:
    def med_ms(m):
        v = np.concatenate([d.ms[m] for d in datasets if m in d.ms])
        return float(np.nanmedian(v)) if np.isfinite(v).any() else np.nan
    ms = {m: med_ms(m) for m in models}
    ms_ens = float(np.nansum([v for k, v in ms.items() if k != "webgazer"]))
    rows = []
    for method, g in tab.groupby("method"):
        e = g["err_cm"].to_numpy()
        lo, hi = bootstrap_ci(e)
        speed = ms.get(method, ms_ens if method.startswith("ens_") else np.nan)
        tot, valid = g["frames"].sum(), g["valid_frames"].sum()
        rows.append({"method": method, "label": LABELS.get(method, method), "clicks": len(e),
                     "mean_cm": np.nanmean(e), "ci95_lo": lo, "ci95_hi": hi, "median_cm": np.nanmedian(e),
                     "rmse_cm": np.sqrt(np.nanmean(e ** 2)), "p90_cm": np.nanpercentile(e, 90),
                     "mean_deg": g["err_deg"].mean(), "jitter_cm": g["jitter_cm"].mean(),
                     "frames_with_output_%": 100 * valid / tot if tot else np.nan,
                     "ms_per_frame": speed, "fps": 1000 / speed if speed and np.isfinite(speed) else np.nan})
    return pd.DataFrame(rows).sort_values("mean_cm").reset_index(drop=True)


def significance(tab: pd.DataFrame, best: str) -> pd.DataFrame:
    from scipy.stats import wilcoxon
    base = tab[tab.method == best].set_index(["session", "click"])["err_cm"]
    out = []
    for m, g in tab.groupby("method"):
        if m == best:
            continue
        x = g.set_index(["session", "click"])["err_cm"].reindex(base.index)
        ok = x.notna() & base.notna()
        if ok.sum() < 6:
            continue
        try:
            p = wilcoxon(x[ok], base[ok]).pvalue
        except ValueError:
            p = np.nan
        out.append({"method": m, "vs": best, "n_pairs": int(ok.sum()), "mean_diff_cm(method-best)": float((x[ok] - base[ok]).mean()),
                    "wilcoxon_p": p})
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------- the individual studies
def fewshot_study(datasets, models, kinds=("ridge", "geometric", "geometric_pop")) -> pd.DataFrame:
    """Error vs number of calibration dots, per calibrator kind."""
    scales = session_scales(datasets, models)
    rows = []
    for kind in kinds:
        for n, grids in CALIB_SUBSETS.items():
            t = run_study(datasets, models, kind, grids, with_stack=False, phases=("test",), scales=scales)
            for m, g in t.groupby("method"):
                rows.append({"kind": kind, "n_points": n, "method": m, "mean_cm": g.err_cm.mean(), "clicks": len(g)})
    return pd.DataFrame(rows)


def head_study(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Error vs how far the head is from where it was during calibration (per calibrator kind)."""
    rows = []
    for kind, t in tables.items():
        t = t[t.head_disp_cm.notna()]
        for lo, hi, label in HEAD_BINS:
            g = t[(t.head_disp_cm >= lo) & (t.head_disp_cm < hi)]
            for m, gm in g.groupby("method"):
                rows.append({"kind": kind, "bin": label, "bin_lo": lo, "method": m, "mean_cm": gm.err_cm.mean(), "clicks": len(gm)})
    return pd.DataFrame(rows)


def drift_study(datasets, models, kind="geometric", n_points=5, modes=("none", "bias", "affine"),
                methods=None) -> pd.DataFrame:
    """Accuracy over a long session. Calibrated once with `n_points` dots, then probe dots arrive over time.
    Test-then-train: each probe is first scored, then (if enabled) used as an implicit calibration sample."""
    scales = session_scales(datasets, models) if kind == "geometric_pop" else None
    rows = []
    for d in datasets:
        if not (d.phase == "probe").any():
            continue
        P, rmse = calibrate_session(d, models, kind, CALIB_SUBSETS[n_points],
                                    population_prior(scales, d.sid, models) if scales else None)
        preds = session_methods(models, P, rmse)
        sel = d.rows("probe")
        for method in (methods or [m for m in ["ens_robust"] + models if m in preds]):
            clicks, med, _, nv = click_aggregate(preds[method][sel], d.click_idx[sel])
            order = np.argsort([d.t_s[sel][d.click_idx[sel] == c][0] for c in clicks])
            for mode in modes:
                ad = OnlineAdapter(mode)
                for rank, j in enumerate(order):
                    if not np.isfinite(med[j]).all():
                        continue
                    c = clicks[j]
                    t = float(d.t_s[sel][d.click_idx[sel] == c][0])
                    tgt = d.target_cm[sel][d.click_idx[sel] == c][0]
                    err = float(np.linalg.norm(ad.correct(med[j]) - tgt))
                    ad.update(med[j], tgt, t)
                    rows.append({"session": d.sid, "method": method, "mode": mode, "probe": rank, "t_min": t / 60, "err_cm": err})
    return pd.DataFrame(rows)


def drift_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Mean error in the first/last third of the probes and the drift slope (cm per 10 minutes)."""
    rows = []
    for (m, mode), g in df.groupby(["method", "mode"]):
        t = g.t_min.to_numpy()
        if len(g) < 6 or np.ptp(t) < 1e-6:
            continue
        lo, hi = np.percentile(t, [33, 67])
        slope = np.polyfit(t, g.err_cm.to_numpy(), 1)[0] * 10
        rows.append({"method": m, "mode": mode, "probes": len(g), "first_third_cm": g[t <= lo].err_cm.mean(),
                     "last_third_cm": g[t >= hi].err_cm.mean(), "slope_cm_per_10min": slope})
    return pd.DataFrame(rows)


def filter_study(datasets, models, kind="geometric") -> pd.DataFrame:
    """Does the stabiliser (One-Euro + fixation snapping + gate) reduce jitter without costing accuracy?
    Applied to the frames of each test click, in time order."""
    raw_j, fil_j, raw_e, fil_e = [], [], [], []
    for d in datasets:
        P, rmse = calibrate_session(d, models, kind)
        pred = session_methods(models, P, rmse)["ens_robust"]
        W, H = d.screen_cm
        for c in np.unique(d.click_idx[d.rows("test")]):
            idx = np.where(d.rows("test") & (d.click_idx == c))[0]
            idx = idx[np.argsort(d.frame_dt_ms[idx])]
            st = GazeStabilizer(bounds=(-8, -8, W + 8, H + 8))
            out = [st.update(pred[i] if np.isfinite(pred[i]).all() else None, d.frame_dt_ms[i] / 1000) for i in idx]
            raw = pred[idx][np.isfinite(pred[idx]).all(1)]
            fil = np.array([o for o in out if o is not None])
            tgt = d.target_cm[idx[0]]
            if len(raw) >= 3 and len(fil) >= 3:
                raw_j.append(np.sqrt(np.mean(np.sum((raw - np.median(raw, 0)) ** 2, 1))))
                fil_j.append(np.sqrt(np.mean(np.sum((fil - np.median(fil, 0)) ** 2, 1))))
                raw_e.append(np.linalg.norm(np.median(raw, 0) - tgt)); fil_e.append(np.linalg.norm(np.median(fil, 0) - tgt))
    if not raw_j:
        return pd.DataFrame()
    return pd.DataFrame([{"variant": "raw per-frame", "jitter_cm": np.mean(raw_j), "click_error_cm": np.mean(raw_e), "clicks": len(raw_j)},
                         {"variant": "stabilised", "jitter_cm": np.mean(fil_j), "click_error_cm": np.mean(fil_e), "clicks": len(fil_j)}])


def interface_study(datasets: list[Dataset], tab: pd.DataFrame, best_single: str) -> pd.DataFrame:
    """Compare the data-collection interfaces (HTML page vs Streamlit): data quality and effort."""
    from scipy.stats import mannwhitneyu
    rows, errs = [], {}
    for iface in sorted({d.interface for d in datasets}):
        ds = [d for d in datasets if d.interface == iface]
        sids = {d.sid for d in ds}
        t = tab[tab.session.isin(sids) & (tab.phase == "test")]
        gaps = []
        for d in ds:
            tt = np.sort(np.unique(d.t_s[d.rows("test")]))
            gaps += list(np.diff(tt))
        off = np.concatenate([d.off_px[d.rows(("calib", "test"))] for d in ds])
        row = {"interface": iface, "sessions": len(ds), "clicks": int(t[t.method == "ens_robust"].shape[0]),
               "frames_per_click": float(t[t.method == "ens_robust"].frames.mean()),
               "median_s_between_clicks": float(np.median(gaps)) if gaps else np.nan,
               "median_click_offset_px": float(np.nanmedian(off)) if np.isfinite(off).any() else np.nan}
        for m in ("ens_robust", best_single):
            e = t[t.method == m].err_cm.to_numpy()
            errs[(iface, m)] = e
            lo, hi = bootstrap_ci(e)
            row[f"{m}_mean_cm"], row[f"{m}_ci_lo"], row[f"{m}_ci_hi"] = float(np.nanmean(e)) if len(e) else np.nan, lo, hi
        j = t[t.method == "ens_robust"].jitter_cm
        row["jitter_cm"] = float(j.mean())
        rows.append(row)
    df = pd.DataFrame(rows)
    ifs = list(df.interface)
    if len(ifs) == 2:
        a, b = errs[(ifs[0], "ens_robust")], errs[(ifs[1], "ens_robust")]
        if len(a) > 3 and len(b) > 3:
            df["mannwhitney_p_(ens_robust)"] = mannwhitneyu(a, b).pvalue
    return df


# ----------------------------------------------------------------------------- everything
@dataclass
class Results:
    models: list
    n_sessions: int
    primary_kind: str
    tab: pd.DataFrame                                   # test clicks, primary calibrator
    summary: pd.DataFrame
    significance: pd.DataFrame
    by_condition: pd.DataFrame
    calibrators: pd.DataFrame                           # kind x method (test clicks)
    fewshot: pd.DataFrame
    head: pd.DataFrame
    drift: pd.DataFrame
    drift_sum: pd.DataFrame
    filtering: pd.DataFrame
    interface: pd.DataFrame
    best_single: str = ""
    best_overall: str = ""
    verdict: str = ""
    notes: list = field(default_factory=list)


def analyse(datasets: list[Dataset], models: list[str], progress=None, fast: bool = False) -> Results:
    say = progress or (lambda *_: None)
    notes = []
    ctx_ok = np.mean([np.isfinite(d.ctx[:, 5]).mean() for d in datasets]) > 0.5
    primary = "geometric" if ctx_ok else "ridge"
    if not ctx_ok:
        notes.append("Head position is missing in the features (re-run extract.py): only the baseline calibrator could be used.")
    kinds = ["ridge", "geometric", "geometric_pop"] if ctx_ok else ["ridge"]
    scales = session_scales(datasets, models) if ctx_ok else {}

    say("Main comparison", 0.05)
    tabs = {k: run_study(datasets, models, k, scales=scales, with_stack=(k == primary)) for k in kinds if k in (primary, "ridge")}
    full = tabs[primary]
    tab = full[full.phase == "test"].reset_index(drop=True)
    summ = summarise(tab, datasets, models)
    best_single = summ[~summ.method.str.startswith("ens_")].iloc[0].method
    best = summ.iloc[0].method
    sig = significance(tab, best)

    cond = []
    for key in ("lighting", "glasses", "head"):
        col = f"cond_{key}"
        if col in tab and tab[col].nunique() > 1:
            for (m, v), g in tab.groupby(["method", col]):
                cond.append({"condition": key, "value": v, "method": m, "mean_cm": g.err_cm.mean(), "clicks": len(g)})
    cond = pd.DataFrame(cond)

    say("Calibrator comparison", 0.2)
    calibs = pd.concat([t[t.phase == "test"].groupby("method").err_cm.mean().rename("mean_cm").reset_index().assign(kind=k)
                        for k, t in tabs.items()], ignore_index=True)
    if ctx_ok and "geometric_pop" in kinds and len(datasets) >= 2:
        tp = run_study(datasets, models, "geometric_pop", with_stack=False, phases=("test",), scales=scales)
        calibs = pd.concat([calibs, tp.groupby("method").err_cm.mean().rename("mean_cm").reset_index().assign(kind="geometric_pop")])

    say("Few-point calibration", 0.35)
    few = fewshot_study(datasets, models, tuple(kinds)) if not fast else pd.DataFrame()
    say("Head movement", 0.6)
    head = head_study({k: t for k, t in tabs.items()})
    say("Drift over time", 0.7)
    drift = drift_study(datasets, models, primary, n_points=5) if (not fast and any((d.phase == "probe").any() for d in datasets)) else pd.DataFrame()
    dsum = drift_summary(drift) if len(drift) else pd.DataFrame()
    if not len(drift) and not fast:
        notes.append("No probe clicks found: record a session with 'long-session probes' to get the drift-over-time study.")
    say("Stabiliser", 0.85)
    filt = filter_study(datasets, models, primary) if not fast else pd.DataFrame()
    say("Interface comparison", 0.95)
    iface = interface_study(datasets, full, best_single) if len({d.interface for d in datasets}) >= 1 else pd.DataFrame()
    if len({d.interface for d in datasets}) < 2:
        notes.append("Only one interface was used; record sessions with both the HTML page and the Streamlit app to compare them.")
    if len(datasets) < 3:
        notes.append("Fewer than 3 sessions: the stacking ensemble and population prior need other sessions to learn from.")
    res = Results(models, len(datasets), primary, tab, summ, sig, cond, calibs, few, head, drift, dsum, filt, iface,
                  best_single, best, notes=notes)
    res.verdict = build_verdict(res)
    say("Done", 1.0)
    return res


# ----------------------------------------------------------------------------- plain-language conclusion
def _g(df: pd.DataFrame, **kw):
    for k, v in kw.items():
        df = df[df[k] == v]
    return df


def build_verdict(r: Results) -> str:
    """Conclusions computed from the tables only; nothing is hard-coded."""
    L = []
    s = r.summary.set_index("method")
    bs, bo = r.best_single, r.best_overall
    L.append(f"**Best single model:** {LABELS.get(bs, bs)}, mean error {s.loc[bs, 'mean_cm']:.2f} cm "
             f"({s.loc[bs, 'mean_deg']:.1f} deg, 95% CI {s.loc[bs, 'ci95_lo']:.2f}-{s.loc[bs, 'ci95_hi']:.2f}) on {int(s.loc[bs, 'clicks'])} test clicks.")
    ens = [m for m in s.index if m.startswith("ens_")]
    if ens:
        be = min(ens, key=lambda m: s.loc[m, "mean_cm"])
        gain = 100 * (s.loc[bs, "mean_cm"] - s.loc[be, "mean_cm"]) / s.loc[bs, "mean_cm"]
        p = r.significance[r.significance.method == (bs if be == bo else be)]["wilcoxon_p"] if len(r.significance) else pd.Series(dtype=float)
        ptxt = f", paired Wilcoxon p = {p.iloc[0]:.3g}" if len(p) and np.isfinite(p.iloc[0]) else ""
        if gain > 0:
            L.append(f"**Combining helps:** {LABELS[be]} reaches {s.loc[be, 'mean_cm']:.2f} cm, {gain:.0f}% lower than the best single model{ptxt}.")
        else:
            L.append(f"**Combining does not beat the best single model here:** best ensemble ({LABELS[be]}) {s.loc[be, 'mean_cm']:.2f} cm vs {s.loc[bs, 'mean_cm']:.2f} cm. "
                     "With models of very different quality, or few sessions, the ensemble can only match the best model.")
    singles = s[~s.index.str.startswith("ens_")].mean_cm
    L.append(f"Single models range from {singles.min():.2f} cm ({LABELS.get(singles.idxmin(), singles.idxmin())}) "
             f"to {singles.max():.2f} cm ({LABELS.get(singles.idxmax(), singles.idxmax())}).")
    if len(r.fewshot):
        f = r.fewshot[(r.fewshot.method == "ens_robust")]
        piv = f.pivot(index="n_points", columns="kind", values="mean_cm")
        if {"ridge", "geometric"} <= set(piv.columns) and 9 in piv.index:
            tgt = piv.loc[9, "ridge"]
            enough = [n for n in piv.index if np.isfinite(piv.loc[n, "geometric"]) and piv.loc[n, "geometric"] <= tgt * 1.05]
            if enough:
                L.append(f"**Fewer calibration points:** the head-aware calibrator with {min(enough)} dot(s) ({piv.loc[min(enough), 'geometric']:.2f} cm) "
                         f"matches the baseline with 9 dots ({tgt:.2f} cm): {9 - min(enough)} fewer clicks.")
            else:
                L.append(f"**Calibration points:** with 9 dots the baseline reaches {tgt:.2f} cm and the head-aware calibrator {piv.loc[9, 'geometric']:.2f} cm; "
                         f"with 3 dots {piv.loc[3, 'geometric']:.2f} cm (baseline {piv.loc[3, 'ridge'] if 3 in piv.index else float('nan'):.2f} cm).")
    if len(r.head):
        h = r.head[(r.head.method == "ens_robust")].pivot(index="bin", columns="kind", values="mean_cm")
        if {"ridge", "geometric"} <= set(h.columns) and ">7 cm" in h.index and np.isfinite(h.loc[">7 cm"]).all():
            L.append(f"**Head movement:** when the head is more than 7 cm from its calibration position the baseline error is {h.loc['>7 cm', 'ridge']:.2f} cm, "
                     f"the head-aware calibrator {h.loc['>7 cm', 'geometric']:.2f} cm.")
    if len(r.drift_sum):
        d = r.drift_sum[r.drift_sum.method == "ens_robust"].set_index("mode")
        if "none" in d.index and "bias" in d.index:
            L.append(f"**Drift in a long session:** without adaptation the error goes from {d.loc['none', 'first_third_cm']:.2f} to {d.loc['none', 'last_third_cm']:.2f} cm "
                     f"({d.loc['none', 'slope_cm_per_10min']:+.2f} cm per 10 min); with implicit calibration from clicks {d.loc['bias', 'first_third_cm']:.2f} to {d.loc['bias', 'last_third_cm']:.2f} cm "
                     f"({d.loc['bias', 'slope_cm_per_10min']:+.2f} cm per 10 min).")
    if len(r.filtering) == 2:
        a, b = r.filtering.iloc[0], r.filtering.iloc[1]
        L.append(f"**Stabiliser:** jitter {a.jitter_cm:.2f} to {b.jitter_cm:.2f} cm, click error {a.click_error_cm:.2f} to {b.click_error_cm:.2f} cm.")
    if len(r.interface) >= 2:
        i = r.interface.set_index("interface")
        win = i["ens_robust_mean_cm"].idxmin()
        other = [x for x in i.index if x != win][0]
        L.append(f"**Interface:** data from the {win} interface give lower combined-model error ({i.loc[win, 'ens_robust_mean_cm']:.2f} cm vs {i.loc[other, 'ens_robust_mean_cm']:.2f} cm "
                 f"for {other}); frames per click {i.loc[win, 'frames_per_click']:.1f} vs {i.loc[other, 'frames_per_click']:.1f}. "
                 "Participants and conditions differ between sessions, so treat this as indicative unless the same people recorded with both.")
    return "\n\n".join(L)
