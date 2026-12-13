"""Figures for the thesis. Every function returns a matplotlib Figure (used by evaluate.py and the Streamlit app)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .analysis import KIND_LABELS, LABELS, Results  # noqa: E402

_PAL = plt.get_cmap("tab10")


def _colors(methods):
    return {m: _PAL(i % 10) for i, m in enumerate(methods)}


def fig_accuracy(r: Results):
    s = r.summary
    col = _colors(s.method)
    fig, ax = plt.subplots(figsize=(8, 0.48 * len(s) + 1.4))
    y = np.arange(len(s))[::-1]
    ax.barh(y, s.mean_cm, xerr=[s.mean_cm - s.ci95_lo, s.ci95_hi - s.mean_cm], color=[col[m] for m in s.method], capsize=3,
            hatch=None)
    for yi, m in zip(y, s.method):
        if m.startswith("ens_"):
            ax.patches[list(s.method).index(m)].set_hatch("//")
    ax.set_yticks(y, s.label)
    ax.set_xlabel("Mean click error on test dots (cm), 95% bootstrap CI")
    ax.set_title("Accuracy (hatched = ensembles)")
    fig.tight_layout()
    return fig


def fig_cdf(r: Results):
    col = _colors(r.summary.method)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for m in r.summary.method:
        e = np.sort(r.tab[r.tab.method == m]["err_cm"].dropna().to_numpy())
        ax.plot(e, np.arange(1, len(e) + 1) / len(e), label=LABELS.get(m, m), color=col[m], ls="--" if m.startswith("ens_") else "-")
    ax.set_xlabel("Click error (cm)"); ax.set_ylabel("Fraction of clicks"); ax.grid(alpha=.3); ax.legend(fontsize=7)
    fig.tight_layout()
    return fig


def fig_conditions(r: Results):
    c = r.by_condition
    if not len(c):
        return None
    keys = list(c.condition.unique())
    fig, axes = plt.subplots(1, len(keys), figsize=(4.6 * len(keys), 4.2), squeeze=False)
    order = list(r.summary.method)
    for ax, k in zip(axes[0], keys):
        piv = c[c.condition == k].pivot(index="method", columns="value", values="mean_cm").reindex(order)
        piv.index = [LABELS.get(m, m) for m in piv.index]
        piv.plot.barh(ax=ax); ax.set_title(k); ax.set_xlabel("Mean error (cm)"); ax.invert_yaxis(); ax.tick_params(labelsize=7)
    fig.tight_layout()
    return fig


def fig_fewshot(r: Results, methods=("ens_robust",)):
    f = r.fewshot
    if not len(f):
        return None
    methods = [m for m in methods if m in set(f.method)] + [r.best_single]
    fig, axes = plt.subplots(1, len(methods), figsize=(5.2 * len(methods), 4), squeeze=False, sharey=True)
    for ax, m in zip(axes[0], methods):
        for kind, g in f[f.method == m].groupby("kind"):
            g = g.sort_values("n_points")
            ax.plot(g.n_points, g.mean_cm, marker="o", label=KIND_LABELS.get(kind, kind))
        ax.set_title(LABELS.get(m, m), fontsize=9); ax.set_xlabel("Calibration dots"); ax.set_xticks(sorted(f.n_points.unique()))
        ax.grid(alpha=.3)
    axes[0][0].set_ylabel("Mean click error (cm)"); axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    return fig


def fig_head(r: Results, methods=("ens_robust",)):
    h = r.head
    if not len(h):
        return None
    methods = [m for m in methods if m in set(h.method)] + [r.best_single]
    fig, axes = plt.subplots(1, len(methods), figsize=(5.2 * len(methods), 4), squeeze=False, sharey=True)
    for ax, m in zip(axes[0], methods):
        piv = h[h.method == m].pivot_table(index=["bin_lo", "bin"], columns="kind", values="mean_cm").reset_index(level=0, drop=True)
        piv.columns = [KIND_LABELS.get(c, c) for c in piv.columns]
        piv.plot.bar(ax=ax, rot=0); ax.set_title(LABELS.get(m, m), fontsize=9)
        ax.set_xlabel("Head distance from its calibration position"); ax.grid(alpha=.3, axis="y")
    axes[0][0].set_ylabel("Mean click error (cm)")
    fig.tight_layout()
    return fig


def fig_drift(r: Results, method="ens_robust", bin_min=1.0):
    d = r.drift
    if not len(d):
        return None
    d = d[d.method == method]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    names = {"none": "Static calibration", "bias": "Implicit calibration (drift tracker)", "affine": "Implicit calibration (affine)"}
    for mode, g in d.groupby("mode"):
        b = (g.t_min // bin_min) * bin_min
        agg = g.groupby(b).err_cm.agg(["mean", "sem"]).fillna(0)
        ax.errorbar(agg.index + bin_min / 2, agg["mean"], yerr=agg["sem"], marker="o", capsize=2, label=names.get(mode, mode))
    ax.set_xlabel("Minutes since calibration"); ax.set_ylabel("Mean click error (cm)"); ax.grid(alpha=.3); ax.legend(fontsize=8)
    ax.set_title(f"Accuracy over a long session ({LABELS.get(method, method)})")
    fig.tight_layout()
    return fig


def fig_pred_vs_target(r: Results):
    shown = [r.best_single] + [m for m in r.summary.method if m.startswith("ens_")][:1]
    col = _colors(shown)
    fig, axes = plt.subplots(1, len(shown), figsize=(5.4 * len(shown), 4), squeeze=False)
    for ax, m in zip(axes[0], shown):
        g = r.tab[r.tab.method == m]
        ax.scatter(g.tx, g.ty, c="k", s=14, label="target")
        ax.scatter(g.px, g.py, c=[col[m]], s=14, label="prediction")
        for _, q in g.iterrows():
            ax.plot([q.tx, q.px], [q.ty, q.py], c=col[m], lw=.5, alpha=.5)
        ax.invert_yaxis(); ax.set_aspect("equal"); ax.set_title(LABELS.get(m, m), fontsize=9)
        ax.set_xlabel("x (cm)"); ax.set_ylabel("y (cm)"); ax.legend(fontsize=7)
    fig.tight_layout()
    return fig


def fig_interface(r: Results):
    i = r.interface
    if len(i) < 2:
        return None
    fig, ax = plt.subplots(figsize=(5, 3.8))
    x = np.arange(len(i))
    for k, (m, off) in enumerate([("ens_robust", -0.2), (r.best_single, 0.2)]):
        v = i[f"{m}_mean_cm"].to_numpy()
        ax.bar(x + off, v, 0.4, yerr=[v - i[f"{m}_ci_lo"].to_numpy(), i[f"{m}_ci_hi"].to_numpy() - v], capsize=3, label=LABELS.get(m, m))
    ax.set_xticks(x, i.interface); ax.set_ylabel("Mean click error (cm)"); ax.legend(fontsize=7); ax.set_title("Data quality by collection interface")
    fig.tight_layout()
    return fig


def all_figures(r: Results) -> dict:
    figs = {"accuracy_bar": fig_accuracy(r), "error_cdf": fig_cdf(r), "by_condition": fig_conditions(r),
            "calibration_points": fig_fewshot(r), "head_movement": fig_head(r), "drift_over_time": fig_drift(r),
            "pred_vs_target": fig_pred_vs_target(r), "interface": fig_interface(r)}
    return {k: v for k, v in figs.items() if v is not None}


def save_all(r: Results, out: Path) -> list[str]:
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    names = []
    for k, f in all_figures(r).items():
        f.savefig(out / f"{k}.png", dpi=150); plt.close(f); names.append(f"{k}.png")
    return names
