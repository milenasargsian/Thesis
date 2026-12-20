"""Statistics with the participant as the unit: average per person first, then across people."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy import stats


def bootstrap_ci(values, n: int = 10000, conf: float = 0.95, seed: int = 0):
    """Percentile bootstrap interval of the mean, resampling participants."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = rng.choice(v, size=(n, len(v)), replace=True).mean(1)
    a = (1 - conf) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def describe(table: pd.DataFrame, value: str, by: str = "model", unit: str = "participant") -> pd.DataFrame:
    """Mean over participants (each participant averaged first) with 95% bootstrap interval."""
    per = table.groupby([by, unit])[value].mean().reset_index()
    rows = []
    for k, g in per.groupby(by):
        lo, hi = bootstrap_ci(g[value])
        rows.append({by: k, "mean": g[value].mean(), "ci_low": lo, "ci_high": hi,
                     "median": g[value].median(), "n_participants": g[unit].nunique()})
    return pd.DataFrame(rows).sort_values("mean")


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    out, running, m = {}, 0.0, len(items)
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def compare_models(wide: pd.DataFrame) -> str:
    """wide: rows = participants (or dots), columns = methods, values = error (lower is better).
    Friedman test across all columns, then pairwise Wilcoxon signed-rank with Holm correction."""
    wide = wide.dropna()
    n, k = wide.shape
    lines = [f"Paired comparison: {n} units x {k} methods.\n"]
    if n < 5 or k < 2:
        return lines[0] + "Too few paired units for tests (need >= 5); results are descriptive only.\n"
    if k >= 3:
        chi2, p = stats.friedmanchisquare(*[wide[c] for c in wide])
        lines.append(f"Friedman chi2({k - 1}) = {chi2:.2f}, p = {p:.4g}, Kendall's W = {chi2 / (n * (k - 1)):.3f}\n")
    raw = {}
    for a, b in itertools.combinations(wide.columns, 2):
        d = wide[a] - wide[b]
        raw[(a, b)] = 1.0 if np.allclose(d, 0) else float(stats.wilcoxon(wide[a], wide[b]).pvalue)
    lines.append("Pairwise Wilcoxon signed-rank, Holm-adjusted p (* = p < .05):\n")
    for (a, b), p in sorted(holm(raw).items(), key=lambda kv: kv[1]):
        lines.append(f"  {a:>22} vs {b:<22} median diff {(wide[a] - wide[b]).median():+.2f}  p = {p:.4g}{' *' if p < .05 else ''}\n")
    return "".join(lines)


def one_sided_wilcoxon(a, b) -> tuple[float, float]:
    """Is a < b? (e.g. fusion error < best single model error). Returns (median difference, p)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 5:
        return float(np.median(a[ok] - b[ok])) if ok.any() else np.nan, np.nan
    return float(np.median(a[ok] - b[ok])), float(stats.wilcoxon(a[ok], b[ok], alternative="less").pvalue)
