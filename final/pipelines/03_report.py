"""Step 3: compare all participants, test fusion, write the report.

    python pipelines/03_report.py            # top-3 models for fusion (default)
    python pipelines/03_report.py --k 2      # top-2

Uses results/sessions/*/ from step 2 and writes results/:
    report.md                 everything below in one readable file
    models_summary.csv        per model: accuracy, raw error, precision, speed, drift (mean over participants + 95% CI)
    fusion_per_dot.csv        every test dot x every method (single models, fusions, oracle)
    fusion_summary.csv        per method: accuracy over participants + 95% CI
    stats.txt                 Friedman + Wilcoxon (H5), disagreement test (H6)
    fig_*.png                 figures for the thesis
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gazecore.fusion import FusionNet, disagreement_cm, weighted, wide_frames  # noqa: E402
from gazecore.geometry import Screen  # noqa: E402
from gazecore.metrics import dot_metrics  # noqa: E402
from gazecore.models import INFOS  # noqa: E402
from gazecore.session import Session  # noqa: E402
from gazecore.stats import compare_models, describe, one_sided_wilcoxon  # noqa: E402

NAMES = {k: v.name for k, v in INFOS.items()} | {"plain_average": "Plain average", "inverse_error": "Inverse-error weights",
                                                 "fusion_net": "Fusion network", "oracle": "Oracle (upper bound)"}
COLORS = {k: v.color for k, v in INFOS.items()} | {"plain_average": "#7f7f7f", "inverse_error": "#4d4d4d",
                                                   "fusion_net": "#000000", "oracle": "#bdbdbd"}


def load(results: Path):
    dirs = sorted(d for d in (results / "sessions").iterdir() if (d / "summary.csv").exists())
    if not dirs:
        raise SystemExit("No evaluated sessions: run pipelines/02_evaluate.py first.")
    cat = lambda name: pd.concat([pd.read_csv(d / name) for d in dirs], ignore_index=True)  # noqa: E731
    return cat("summary.csv"), cat("dots.csv"), cat("predictions.csv")


def deg(cm, dist):
    return np.degrees(np.arctan(np.asarray(cm, float) / dist))


# ------------------------------------------------------------------ fusion (H5) and disagreement (H6)
def run_fusion(summary, pred, screens, dists, k):
    rank = summary.groupby("model").cv_error_deg.mean().sort_values()          # calibration data only
    top = list(rank.index[:k])
    w = wide_frames(pred, top)
    w = w[w.phase.isin(["val", "probe"])].copy()                                # out-of-sample predictions only
    parts = sorted(w.participant.unique())
    out = []
    w["base_x"], w["base_y"] = np.nan, np.nan
    for pid in parts:                                                           # inverse-error base per participant
        cv = summary[(summary.participant == pid)].set_index("model").cv_error_cm
        wt = {m: 1 / max(cv.get(m, np.inf), 0.1) ** 2 for m in top}
        idx = w.participant == pid
        b = weighted(w[idx], top, wt)
        w.loc[idx, "base_x"], w.loc[idx, "base_y"] = b[:, 0], b[:, 1]
        w.loc[idx, "avg_x"], w.loc[idx, "avg_y"] = weighted(w[idx], top, None).T
    can_net = len(parts) >= 3
    for pid in parts:
        test = w[(w.participant == pid) & (w.phase == "val")]
        if test.empty:
            continue
        preds = {"plain_average": test[["avg_x", "avg_y"]].to_numpy(), "inverse_error": test[["base_x", "base_y"]].to_numpy()}
        preds |= {m: test[[f"px_{m}", f"py_{m}"]].to_numpy() for m in top}
        if can_net:
            train = w[w.participant != pid]
            try:
                net = FusionNet(top).fit(train, train[["base_x", "base_y"]].to_numpy())
                preds["fusion_net"] = net.predict(test, test[["base_x", "base_y"]].to_numpy())
            except ValueError as e:
                print(f"[report] fusion network skipped for {pid}: {e}")
        scr = screens[pid]
        dis = disagreement_cm(test, top)
        for did, idx in test.groupby("dot_id").indices.items():
            g = test.iloc[idx]
            tgt, eye = g[["tx", "ty"]].iloc[0].to_numpy(), g[["eye_x_cm", "eye_y_cm", "eye_z_cm"]].to_numpy()
            row = {"participant": pid, "dot_id": did, "disagreement_deg": float(deg(np.nanmean(dis[idx]), dists[pid]))}
            for name, P in preds.items():
                row[name] = dot_metrics(P[idx], tgt, eye, scr).get("err_deg", np.nan)
            row["oracle"] = min(row[m] for m in top if np.isfinite(row[m])) if any(np.isfinite(row[m]) for m in top) else np.nan
            out.append(row)
    return top, pd.DataFrame(out), can_net


# ------------------------------------------------------------------ figures
def figures(res: Path, dots: pd.DataFrame, models_tab: pd.DataFrame, fus: pd.DataFrame, top: list[str]):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "axes.edgecolor": "#888"})
    val = dots[dots.phase == "val"]
    per = val.groupby(["model", "participant"]).err_deg.mean().reset_index()

    # 1. calibrated accuracy per model: participants as dots, mean + 95% CI
    order = models_tab.sort_values("acc_deg").model.tolist()
    fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(order) + 1.3))
    for i, m in enumerate(order[::-1]):
        r = models_tab.set_index("model").loc[m]
        ax.hlines(i, r.acc_ci_low, r.acc_ci_high, color="#333", lw=2)
        ax.scatter(per[per.model == m].err_deg, np.full((per.model == m).sum(), i) + 0.18, s=14, color=COLORS[m], alpha=.7, lw=0)
        ax.scatter(r.acc_deg, i, s=70, color=COLORS[m], edgecolor="#222", zorder=3)
        ax.text(r.acc_ci_high + 0.08, i, f"{r.acc_deg:.2f}°", va="center", fontsize=9)
    ax.set_yticks(range(len(order)), [NAMES[m] for m in order[::-1]])
    ax.set_xlabel("Error on test dots after calibration (degrees) - lower is better")
    ax.set_title("Calibrated accuracy (mean, 95% CI; small dots = participants)", loc="left", fontweight="bold")
    ax.set_xlim(left=0); ax.grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig(res / "fig_accuracy.png", dpi=200); plt.close(fig)

    # 2. raw vs calibrated (models that have a raw output)
    rv = models_tab.dropna(subset=["raw_deg"]).sort_values("acc_deg")
    if len(rv):
        fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(rv) + 1.3))
        for i, (_, r) in enumerate(rv[::-1].iterrows()):
            ax.plot([r.acc_deg, r.raw_deg], [i, i], color="#bbb", lw=2, zorder=1)
            ax.scatter(r.raw_deg, i, s=60, facecolor="white", edgecolor=COLORS[r.model], lw=2, zorder=2, label="raw" if i == 0 else None)
            ax.scatter(r.acc_deg, i, s=60, color=COLORS[r.model], edgecolor="#222", zorder=3, label="calibrated" if i == 0 else None)
        ax.set_yticks(range(len(rv)), [NAMES[m] for m in rv.model[::-1]])
        ax.set_xlabel("Error on test dots (degrees)"); ax.set_xlim(left=0); ax.grid(axis="y", visible=False)
        ax.legend(frameon=False, loc="lower right")
        ax.set_title("Raw (as published) vs after calibration", loc="left", fontweight="bold")
        fig.tight_layout(); fig.savefig(res / "fig_raw_vs_calibrated.png", dpi=200); plt.close(fig)

    # 3. drift: error vs minutes since calibration (test dots + probe blocks), mean over participants
    later = dots[dots.phase.isin(["val", "probe"])].copy()
    later["slot"] = np.where(later.phase == "val", 0, later.block)
    g = later.groupby(["model", "slot", "participant"]).agg(err=("err_deg", "mean"), mins=("minutes", "mean")).reset_index()
    g = g.groupby(["model", "slot"]).agg(err=("err", "mean"), mins=("mins", "mean")).reset_index()
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for m in order:
        d = g[g.model == m].sort_values("mins")
        ax.plot(d.mins, d.err, marker="o", ms=5, lw=2, color=COLORS[m], label=NAMES[m])
    ax.set_xlabel("Minutes since calibration"); ax.set_ylabel("Error (degrees)"); ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.set_title("Drift: does the error grow during the session?", loc="left", fontweight="bold")
    fig.tight_layout(); fig.savefig(res / "fig_drift.png", dpi=200); plt.close(fig)

    if fus.empty:
        return
    # 4. fusion methods vs the top single models
    methods = [c for c in [*top, "plain_average", "inverse_error", "fusion_net", "oracle"] if c in fus]
    pp = fus.groupby("participant")[methods].mean()
    mean = pp.mean().reindex(methods)
    fig, ax = plt.subplots(figsize=(7.5, 0.5 * len(methods) + 1.3))
    for i, m in enumerate(methods[::-1]):
        ax.scatter(pp[m], np.full(len(pp), i) + 0.18, s=14, color=COLORS[m], alpha=.6, lw=0)
        ax.scatter(mean[m], i, s=70, color=COLORS[m], edgecolor="#222", zorder=3)
        ax.text(mean[m] + 0.08, i, f"{mean[m]:.2f}°", va="center", fontsize=9)
    ax.set_yticks(range(len(methods)), [NAMES[m] for m in methods[::-1]])
    ax.set_xlabel("Error on test dots (degrees), people never seen by the fusion network")
    ax.set_xlim(left=0); ax.grid(axis="y", visible=False)
    ax.set_title(f"Fusion of the top-{len(top)} models", loc="left", fontweight="bold")
    fig.tight_layout(); fig.savefig(res / "fig_fusion.png", dpi=200); plt.close(fig)

    # 5. disagreement vs error (H6)
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.scatter(fus.disagreement_deg, fus.inverse_error, s=14, color="#4d4d4d", alpha=.6, lw=0)
    ax.set_xlabel("Disagreement between the top models (degrees)"); ax.set_ylabel("Error of the fused estimate (degrees)")
    ax.set_title("H6: when the models disagree, is the estimate worse?", loc="left", fontweight="bold")
    fig.tight_layout(); fig.savefig(res / "fig_disagreement.png", dpi=200); plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")
    ap.add_argument("--k", type=int, default=3, help="number of top models to fuse")
    a = ap.parse_args()
    res = Path(a.results)
    summary, dots, pred = load(res)
    parts = sorted(summary.participant.unique())
    screens, dists, people = {}, {}, {}
    for pid in parts:
        s = Session(Path(a.data) / pid)
        screens[pid], dists[pid] = s.screen, s.distance_cm
        people.setdefault(str(s.meta.get("participant", pid)), []).append(pid)
    n = len(parts)
    repeated = {p: v for p, v in people.items() if len(v) > 1}
    same_person_note = ""
    if repeated:
        same_person_note = ("**Warning:** several sessions have the same participant ID ("
                            + "; ".join(f"{p}: {', '.join(v)}" for p, v in repeated.items())
                            + "). They are counted as different people, which overstates the evidence. Move pilot "
                              "sessions out of the data folder, or give every person their own ID.\n\n")
        print("[report] WARNING: same participant ID in several sessions: "
              + "; ".join(f"{p}: {', '.join(v)}" for p, v in repeated.items()))

    # ---- single models
    val = dots[dots.phase == "val"]
    acc = describe(val, "err_deg").rename(columns={"mean": "acc_deg", "ci_low": "acc_ci_low", "ci_high": "acc_ci_high", "median": "acc_median_of_people"})
    raw = val.groupby(["model", "participant"]).raw_err_deg.mean().groupby("model").mean().rename("raw_deg")
    other = summary.groupby("model")[["prec_s2s_deg", "prec_sd_deg", "availability", "ms_per_frame", "cv_error_deg", "drift_slope_deg_per_min"]].mean()
    models_tab = acc.set_index("model").join(raw).join(other).reset_index().sort_values("acc_deg")
    models_tab.insert(1, "name", models_tab.model.map(NAMES))
    models_tab.to_csv(res / "models_summary.csv", index=False)

    wide = val.groupby(["participant", "model"]).err_deg.mean().unstack()
    unit = "participants"
    if n < 5:                                   # too few people: compare per test dot instead (weaker)
        wide = val.pivot_table(index=["participant", "dot_id"], columns="model", values="err_deg")
        unit = "test dots (fewer than 5 participants, so dots are the units; this overstates certainty)"
    lines = [f"# Statistics\n\nUnits: {unit}\n\n## Six models (H5, part 1)\n", compare_models(wide)]

    # ---- fusion
    top, fus, can_net = run_fusion(summary, pred, screens, dists, a.k)
    if not fus.empty:
        fus.to_csv(res / "fusion_per_dot.csv", index=False)
        methods = [c for c in [*top, "plain_average", "inverse_error", "fusion_net", "oracle"] if c in fus]
        long = fus.melt(id_vars=["participant", "dot_id"], value_vars=methods, var_name="method", value_name="err_deg")
        fsum = describe(long, "err_deg", by="method")
        fsum.insert(1, "name", fsum.method.map(NAMES))
        fsum.to_csv(res / "fusion_summary.csv", index=False)
        best_single = top[0]
        pp = fus.groupby("participant")[methods].mean()
        lines.append(f"\n## Fusion of top-{len(top)} models ({', '.join(top)}; chosen by calibration CV error)\n"
                     f"  'Best single model' = {best_single}: best calibration CV error, chosen before looking at test dots.\n")
        for m in ["fusion_net", "inverse_error", "plain_average"]:
            if m in pp:
                d, p = one_sided_wilcoxon(pp[m], pp[best_single]) if n >= 5 else \
                    one_sided_wilcoxon(fus[m], fus[best_single])
                lines.append(f"  {NAMES[m]} < {NAMES[best_single]}?  median diff {d:+.2f} deg, one-sided Wilcoxon p = {p:.4g}\n")
        # H6
        rhos = [stats.spearmanr(g.disagreement_deg, g.inverse_error, nan_policy="omit").statistic
                for _, g in fus.groupby("participant") if len(g) >= 5]
        rhos = np.array([r for r in rhos if np.isfinite(r)])
        if len(rhos):
            p6 = stats.wilcoxon(rhos, alternative="greater").pvalue if len(rhos) >= 5 else np.nan
            lines.append(f"\n## H6: disagreement vs error\n  Spearman rho per participant: median {np.median(rhos):+.2f} "
                         f"(n = {len(rhos)}); one-sample Wilcoxon rho > 0: p = {p6:.4g}\n")
    else:
        fsum = pd.DataFrame()
    (res / "stats.txt").write_text("".join(lines), encoding="utf-8")
    figures(res, dots, models_tab, fus, top)

    # ---- report
    def table(df, cols, fmt):
        h = "| " + " | ".join(c for c, _ in cols) + " |\n|" + "---|" * len(cols) + "\n"
        for _, r in df.iterrows():
            h += "| " + " | ".join(fmt.get(k, "{}").format(r[k]) if pd.notna(r[k]) else "–" for _, k in cols) + " |\n"
        return h
    f2 = "{:.2f}"
    md = [f"# Gaze model comparison\n\n{n} participant(s). Calibration: 9 dots; test: 16 different dots; drift: probe dots "
          f"over the session. Errors in degrees of visual angle; each participant averaged first; 95% bootstrap CI over participants.\n\n", same_person_note,
          "## Six models\n\n",
          table(models_tab, [("Model", "name"), ("Accuracy (°)", "acc_deg"), ("95% CI low", "acc_ci_low"), ("95% CI high", "acc_ci_high"),
                             ("Raw (°)", "raw_deg"), ("Precision S2S (°)", "prec_s2s_deg"), ("Face found", "availability"),
                             ("ms / frame", "ms_per_frame"), ("Drift (°/min)", "drift_slope_deg_per_min"), ("Calib. CV (°)", "cv_error_deg")],
                {"acc_deg": f2, "acc_ci_low": f2, "acc_ci_high": f2, "raw_deg": f2, "prec_s2s_deg": f2, "availability": "{:.0%}",
                 "ms_per_frame": "{:.0f}", "drift_slope_deg_per_min": "{:+.3f}", "cv_error_deg": f2}),
          "\n*Raw*: the same accuracy measure without calibration (angle models: their gaze ray meets the screen; "
          "WebEyeTrack: its own screen point). Models without a raw output show –.\n\n![accuracy](fig_accuracy.png)\n\n![raw vs calibrated](fig_raw_vs_calibrated.png)\n\n"
          "![drift](fig_drift.png)\n\n"]
    if not fsum.empty:
        md += [f"## Fusion (top-{len(top)}: {', '.join(NAMES[m] for m in top)})\n\n",
               ("" if can_net else "*Fusion network needs at least 3 participants (it is always tested on a person it was not trained on); skipped.*\n\n"),
               table(fsum, [("Method", "name"), ("Error (°)", "mean"), ("95% CI low", "ci_low"), ("95% CI high", "ci_high"), ("Participants", "n_participants")],
                     {"mean": f2, "ci_low": f2, "ci_high": f2}),
               "\n![fusion](fig_fusion.png)\n\n![disagreement](fig_disagreement.png)\n\n"]
    md += ["## Statistics\n\n```\n", "".join(lines), "```\n"]
    (res / "report.md").write_text("".join(md), encoding="utf-8")
    print(models_tab[["name", "acc_deg", "raw_deg", "prec_s2s_deg", "ms_per_frame"]].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    if not fsum.empty:
        print(fsum[["name", "mean", "ci_low", "ci_high"]].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"\n[report] written to {res}/report.md")


if __name__ == "__main__":
    main()
