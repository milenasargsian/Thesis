"""Step 5: where people looked on the web page, per element and per general interface role.

    python pipelines/05_web_report.py                                  # best model from step 2, all web sessions
    python pipelines/05_web_report.py --models webeyetrack unigaze     # main model first; the others are a robustness check
    python pipelines/05_web_report.py --labels labels_human1.csv       # use a person's labels instead of the LLM's

Needs: 01_extract.py --web (model output on the web frames), 02_evaluate.py (to pick the best model),
04_label_page.py (labels). For every participant:
  1. the model is calibrated on that person's dots (calibration + test dots: 25 points)
  2. each gaze sample is smoothed and matched to the page element under it at that moment, using the
     layout snapshot shown on screen at that time (scrolling is handled; samples while the page was
     scrolling fast are left out, because the eyes cannot fixate on moving content)
  3. strict hit = inside the element; snapped hit = within --snap-cm of it (webcam error is ~2-4 cm)
Outcomes per role / option / attribute: share of viewing time, time to first look, visits, share of
people who never looked, attention per screen area; free viewing vs the task; below the fold;
choice prediction; stated importance vs gaze; LLM vs human labels.
Writes results/web/<page>/: samples.csv, per_participant.csv, report.md, figures.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gazecore.models import INFOS, MODEL_KEYS  # noqa: E402
from gazecore.session import Session, find_sessions  # noqa: E402
from gazecore.sessioncal import ModelCalibration, frame_table, load_context, model_features  # noqa: E402
from gazecore.stats import bootstrap_ci, holm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SCROLL_GUARD_S = 0.15          # samples this close to a scroll step are left out
PHASES = ["free", "goal"]
PHASE_NAMES = {"free": "Free viewing", "goal": "Task"}
PHASE_COLORS = {"free": "#257de0", "goal": "#f47230"}
warnings.filterwarnings("ignore", message="Mean of empty slice")
warnings.filterwarnings("ignore", message="All-NaN slice")


def pct(x) -> str:
    return "–" if x is None or not np.isfinite(x) else f"{x:.1%}"


def num(x, fmt=".2f") -> str:
    return "–" if x is None or not np.isfinite(x) else format(x, fmt)


# ------------------------------------------------------------------ gaze -> elements
def best_model(results: Path) -> str | None:
    f = sorted(results.glob("sessions/*/summary.csv"))
    if not f:
        return None
    s = pd.concat(pd.read_csv(x) for x in f)
    return s.groupby("model").acc_deg.mean().idxmin()


def calibrate(s: Session, key: str, fit_dots: str) -> ModelCalibration | None:
    tab = frame_table(s)
    if tab.empty:
        return None
    F, _ = model_features(s, key, tab.frame.to_numpy())
    eye = tab[["eye_x_cm", "eye_y_cm", "eye_z_cm"]].to_numpy(float)
    use = tab.phase.isin(["calib", "val"] if fit_dots == "calib+val" else ["calib"]).to_numpy()
    try:
        mc = ModelCalibration(s, key).fit(F, eye, tab[["tx", "ty"]].to_numpy(float), tab.dot_id.to_numpy(), use)
    except ValueError as e:
        print(f"[web] {s.sid}: {key}: calibration failed ({e})")
        return None
    mc.eye_scale = tab.attrs["eye_scale"]
    return mc


def hit_test(gx: float, gy: float, boxes: np.ndarray, snap_px: float) -> tuple[int, str]:
    """Element id under (gx, gy) and 'strict' / 'snapped' / 'none'. Boxes: (n,5) id,left,top,w,h."""
    if not len(boxes):
        return -1, "none"
    l, t, w, h = boxes[:, 1], boxes[:, 2], boxes[:, 3], boxes[:, 4]
    dx = np.maximum.reduce([l - gx, np.zeros_like(l), gx - (l + w)])
    dy = np.maximum.reduce([t - gy, np.zeros_like(t), gy - (t + h)])
    dist = np.hypot(dx, dy)
    inside = dist == 0
    if inside.any():
        area = np.where(inside, w * h, np.inf)               # nested boxes: the smallest is the most specific
        return int(boxes[np.argmin(area), 0]), "strict"
    j = int(np.argmin(dist))
    return (int(boxes[j, 0]), "snapped") if dist[j] <= snap_px else (-1, "none")


def role_areas(boxes: np.ndarray, roles_of: dict, vw: int, vh: int) -> dict:
    """Visible screen area per role in this snapshot (clipped to the screen)."""
    out: dict = {}
    for i, l, t, w, h in boxes:
        a = max(0.0, min(l + w, vw) - max(l, 0)) * max(0.0, min(t + h, vh) - max(t, 0))
        r = roles_of.get(int(i), "other")
        out[r] = out.get(r, 0.0) + a
    return out


def samples_for(s: Session, key: str, mc: ModelCalibration, labels: pd.DataFrame, snap_cm: float, smooth: int) -> pd.DataFrame:
    ctx = load_context(s, "web_", scale=mc.eye_scale)
    fr = s.frames.merge(ctx, on="frame")
    F, _ = model_features(s, key, fr.frame.to_numpy(), prefix="web_")
    eye = fr[["eye_x_cm", "eye_y_cm", "eye_z_cm"]].to_numpy(float)
    P = mc.predict(F, eye)
    lab = labels.set_index("key")
    rows = []
    for w in s.web_phases:
        m = ((fr.t >= w.t0) & (fr.t <= w.t1)).to_numpy()
        if not m.any() or not len(w.dom):
            continue
        px_per_cm = w.vw / s.screen.w_cm
        g = pd.DataFrame({"t": fr.t[m].to_numpy(), "gx": P[m, 0] * px_per_cm, "gy": P[m, 1] * (w.vh / s.screen.h_cm)})
        ok = g[["gx", "gy"]].notna().all(axis=1)
        # running median over the last `smooth` valid samples: removes single-frame spikes without lag on a dwell
        g.loc[ok, ["gx", "gy"]] = g.loc[ok, ["gx", "gy"]].rolling(smooth, min_periods=1, center=True).median().to_numpy()
        snap = w.snapshot_at(g.t.to_numpy())
        scroll = np.array([[d[0], d[1]] for d in w.dom])
        steps = w.dom_t[1:][np.any(np.diff(scroll, axis=0) != 0, axis=1)]          # times the page moved
        key_of = {i: e["key"] for i, e in w.elements.items()}
        roles_of = {i: lab.role.get(k, "other") if k in lab.index else "unlabelled" for i, k in key_of.items()}
        area_cache: dict = {}
        for r, (t, gx, gy, si) in enumerate(zip(g.t, g.gx, g.gy, snap)):
            row = {"participant": s.meta["participant"], "session": s.sid, "model": key, "phase": w.name, "page": w.page,
                   "t": t, "rel_t": t - w.t0, "gx": gx, "gy": gy, "status": "ok", "elem": -1, "hit": "none"}
            if si < 0:
                row["status"] = "no_layout"
            elif not np.isfinite(gx):
                row["status"] = "no_gaze"
            elif len(steps) and np.min(np.abs(steps - t)) < SCROLL_GUARD_S:
                row["status"] = "scrolling"
            elif not (-0.05 * w.vw <= gx <= 1.05 * w.vw and -0.05 * w.vh <= gy <= 1.05 * w.vh):
                row["status"] = "off_screen"
            if si >= 0:
                sx, sy, boxes = w.dom[si]
                row["page_x"], row["page_y"] = gx + sx, gy + sy
                if row["status"] == "ok":
                    row["elem"], row["hit"] = hit_test(gx, gy, boxes, snap_cm * px_per_cm)
                if si not in area_cache:
                    area_cache[si] = role_areas(boxes, roles_of, w.vw, w.vh)
                row.update({f"area_{k}": v for k, v in area_cache[si].items()})
            rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # element -> key and labels (element ids are per phase, keys are the same for everyone)
    keys = {(w.name, i): e for w in s.web_phases for i, e in w.elements.items()}
    info = [keys.get((p, int(e)), {}) if e >= 0 else {} for p, e in zip(df.phase, df.elem)]
    df["key"] = [d.get("key") for d in info]
    df["page_top"] = [d["page_box"][1] if d else np.nan for d in info]
    for c in ("role", "option", "attribute", "meaning"):
        df[c] = [lab[c].get(k) if k in lab.index else (None if k is None else ("unlabelled" if c == "role" else None)) for k in df.key]
    df.loc[(df.status == "ok") & df.key.isna(), "role"] = "whitespace"
    vh = {w.name: w.vh for w in s.web_phases}
    df["below_fold"] = df.page_top >= df.phase.map(vh)
    return df


# ------------------------------------------------------------------ per-participant outcomes
def runs(mask: np.ndarray) -> int:
    m = np.asarray(mask, bool)
    return int(m[0] + np.sum(m[1:] & ~m[:-1])) if len(m) else 0


def participant_table(df: pd.DataFrame, field: str, values: list) -> pd.DataFrame:
    out = []
    for (pid, model, phase), g in df.groupby(["participant", "model", "phase"]):
        v = g[g.status == "ok"]
        n = len(v)
        if not n:
            continue
        area_cols = [c for c in g.columns if c.startswith("area_")]
        tot_area = v[area_cols].fillna(0).sum(axis=1).replace(0, np.nan) if area_cols else None
        for val in values:
            hit = (v[field] == val).to_numpy()
            row = {"participant": pid, "model": model, "phase": phase, field: val, "n_samples": n,
                   "dwell_share": hit.mean(), "dwell_s": hit.sum() / n * (g.rel_t.max() - g.rel_t.min()),
                   "first_look_s": float(v.rel_t[hit].min()) if hit.any() else np.nan, "visits": runs(hit), "looked": bool(hit.any())}
            if field == "role" and tot_area is not None and f"area_{val}" in v:
                row["area_share"] = float((v[f"area_{val}"].fillna(0) / tot_area).mean())
                row["attention_index"] = row["dwell_share"] / row["area_share"] if row["area_share"] > 0 else np.nan
            out.append(row)
    return pd.DataFrame(out)


def group_means(per: pd.DataFrame, field: str, value: str = "dwell_share") -> pd.DataFrame:
    rows = []
    for (phase, v), g in per.groupby(["phase", field]):
        lo, hi = bootstrap_ci(g[value])
        rows.append({"phase": phase, field: v, "mean": g[value].mean(), "ci_low": lo, "ci_high": hi,
                     "never_looked": 1 - g.looked.mean(), "first_look_s": g.first_look_s.median(),
                     "visits": g.visits.mean(), "n": g.participant.nunique(),
                     **({"attention_index": g.attention_index.median()} if "attention_index" in g else {})})
    return pd.DataFrame(rows)


def free_vs_goal(per: pd.DataFrame, field: str) -> pd.DataFrame:
    w = per.pivot_table(index=["participant", field], columns="phase", values="dwell_share").reset_index()
    if not set(PHASES) <= set(w.columns):
        return pd.DataFrame()
    rows, ps = [], {}
    for v, g in w.dropna(subset=PHASES).groupby(field):
        d = g.goal - g.free
        p = stats.wilcoxon(g.goal, g.free).pvalue if len(g) >= 5 and (d != 0).any() else np.nan
        rows.append({field: v, "free": g.free.mean(), "goal": g.goal.mean(), "diff": d.mean(), "n": len(g), "p": p})
        if np.isfinite(p):
            ps[v] = p
    out = pd.DataFrame(rows)
    adj = holm(ps)
    out["p_holm"] = out[field].map(adj)
    return out.sort_values("diff", ascending=False)


# ------------------------------------------------------------------ figures
def figures(out: Path, gm: pd.DataFrame, inv: dict | None, samples: pd.DataFrame, labels: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from scipy.ndimage import gaussian_filter
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#888", "figure.dpi": 150})
    # 1. share of viewing time per role, free viewing vs task
    roles = gm[gm.phase == "goal"].sort_values("mean").role.tolist() or gm.role.unique().tolist()
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(roles) + 1.2))
    for j, ph in enumerate(PHASES):
        g = gm[gm.phase == ph].set_index("role").reindex(roles)
        y = np.arange(len(roles)) + (0.2 if ph == "free" else -0.2)
        ax.barh(y, g["mean"] * 100, height=0.38, color=PHASE_COLORS[ph], label=PHASE_NAMES[ph])
        ax.errorbar(g["mean"] * 100, y, xerr=[(g["mean"] - g.ci_low).clip(lower=0) * 100, (g.ci_high - g["mean"]).clip(lower=0) * 100],
                    fmt="none", ecolor="#444", elinewidth=1, capsize=0)
    ax.set_yticks(range(len(roles)), [r.replace("_", " ") for r in roles])
    ax.set_xlabel("share of viewing time (%), mean over participants, 95% CI")
    ax.grid(axis="x", color="#e6e6e6")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "fig_roles.png")
    plt.close(fig)

    # 2. attention per area: >1 = looked at more than its size on screen predicts
    if "attention_index" in gm:
        from matplotlib.ticker import FixedLocator, NullLocator
        ar = [r for r in roles if r != "whitespace"]                  # whitespace has no area
        fig, ax = plt.subplots(figsize=(7, 0.36 * len(ar) + 1.2))
        for ph in PHASES:
            g = gm[gm.phase == ph].set_index("role").reindex(ar)
            ax.scatter(g.attention_index.where(g.attention_index > 0), range(len(ar)), s=40, color=PHASE_COLORS[ph],
                       label=PHASE_NAMES[ph], zorder=3)
        ax.axvline(1, color="#888", lw=1, ls="--")
        ax.set_xscale("log")
        ticks = [0.1, 0.25, 0.5, 1, 2, 4]
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
        ax.set_yticks(range(len(ar)), [r.replace("_", " ") for r in ar])
        ax.set_xlabel("attention per screen area (share of viewing time / share of visible area), median")
        ax.grid(axis="x", color="#e6e6e6")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(out / "fig_attention_index.png")
        plt.close(fig)

    # 3. the page with where people looked (all participants, main model)
    if inv:
        W, H = inv["page_w"], inv["page_h"]
        for ph in PHASES:
            g = samples[(samples.phase == ph) & (samples.status == "ok")].dropna(subset=["page_x", "page_y"])
            if g.empty:
                continue
            scale = 4
            hist, _, _ = np.histogram2d(g.page_y, g.page_x, bins=[H // scale, W // scale], range=[[0, H], [0, W]])
            heat = gaussian_filter(hist, sigma=30 / scale)                      # ~1 cm at a laptop screen
            heat = heat / heat.max() if heat.max() > 0 else heat
            fig, ax = plt.subplots(figsize=(6, 6 * H / W))
            ax.set_xlim(0, W)
            ax.set_ylim(H, 0)
            ax.set_aspect("equal")
            ax.axis("off")
            for e in inv["elements"]:
                if e.get("hidden_initially"):
                    continue
                x, y, w, h = e["page_box"]
                ax.add_patch(Rectangle((x, y), w, h, fill=False, lw=0.4, ec="#9a9a9a"))
            ax.axhline(inv["vh"], color="#666", lw=0.8, ls="--")
            ax.text(W - 8, inv["vh"] - 8, "fold (first screen)", ha="right", va="bottom", fontsize=7, color="#555")
            ax.imshow(np.ma.masked_less(heat, 0.03), extent=[0, W, H, 0], cmap="Blues", alpha=0.75, vmin=0, vmax=1, zorder=2)
            ax.set_title(f"{PHASE_NAMES[ph]}: where people looked ({g.participant.nunique()} participants)", fontsize=9)
            fig.tight_layout()
            fig.savefig(out / f"fig_page_{ph}.png")
            plt.close(fig)


# ------------------------------------------------------------------ main
ROLES = ["heading", "navigation", "body_text", "image_media", "price", "spec_data", "rating_review",
         "button_cta", "form_input", "ad_promo", "fine_print", "other"]      # as in 04_label_page.py


def read_label_file(p: Path, ref: pd.DataFrame) -> pd.DataFrame:
    """A person's label file as Excel saves it: any separator or encoding. If Excel turned keys into
    numbers (1.0 -> 1), the keys are restored from the row order, which is the template's order."""
    h = None
    if p.suffix.lower() == ".xlsx":
        warnings.filterwarnings("ignore", message="Data Validation extension is not supported")
        try:
            h = pd.read_excel(p, sheet_name="Labels" if "Labels" in pd.ExcelFile(p).sheet_names else 0, dtype=str)
        except ImportError:
            raise SystemExit("Reading .xlsx needs openpyxl: pip install openpyxl")
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        if h is not None:
            break
        try:
            h = pd.read_csv(p, sep=None, engine="python", dtype=str, encoding=enc)
        except UnicodeDecodeError:
            continue
    h.columns = [str(c).strip().lower() for c in h.columns]
    if "role" not in h or "key" not in h:
        raise SystemExit(f"{p}: needs the columns key and role (start from labels_human_TEMPLATE.csv)")
    if not set(h.key.dropna()) <= set(ref.key):
        if len(h) != len(ref):
            raise SystemExit(f"{p}: {len(h)} rows, but the page has {len(ref)} elements: do not add, delete or sort rows")
        h["key"] = ref.key.to_numpy()
    h["role"] = h.role.fillna("").str.strip().str.lower().str.replace(r"[\s-]+", "_", regex=True)
    bad = h[(h.role != "") & ~h.role.isin(ROLES)]
    if len(bad):
        print(f"[web] WARNING {p.name}: {len(bad)} roles are not in the list (e.g. {', '.join(bad.role.unique()[:5])}); "
              f"they count as disagreements. Allowed: {', '.join(ROLES)}")
    empty = (h.role == "").sum()
    if empty:
        print(f"[web] WARNING {p.name}: {empty} rows have no role; they are left out of the comparison")
    return h[h.role != ""]


def kappa_section(d: Path, llm: pd.DataFrame) -> list[str]:
    from sklearn.metrics import cohen_kappa_score
    # every labels*.csv / labels*.xlsx except the LLM's own file, the templates and Excel's lock files
    humans = sorted(p for p in [*d.glob("labels*.csv"), *d.glob("labels*.xlsx")]
                    if not p.stem.startswith("labels_llm") and "TEMPLATE" not in p.name and not p.name.startswith("~$"))
    lab = {"LLM": llm.set_index("key").role}
    for p in humans:
        h = read_label_file(p, llm)
        if len(h):
            lab[p.stem.replace("labels_", "") if p.stem != "labels" else "human"] = h.set_index("key").role
    if len(lab) < 2:
        return ["*No human labels yet (webapps/<page>/labels_human1.xlsx, labels_human2.xlsx): LLM vs human agreement not computed.*\n"]
    lines = ["| Pair | Elements | Agreement | Cohen's kappa |\n|---|---|---|---|\n"]
    names = list(lab)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = lab[names[i]], lab[names[j]]
            k = a.index.intersection(b.index)
            if len(k):
                lines.append(f"| {names[i]} vs {names[j]} | {len(k)} | {(a[k] == b[k]).mean():.0%} | {cohen_kappa_score(a[k], b[k]):.2f} |\n")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")
    ap.add_argument("--models", nargs="+", choices=MODEL_KEYS, help="default: the most accurate model in step 2")
    ap.add_argument("--labels", default="labels_llm.csv", help="file in webapps/<page>/")
    ap.add_argument("--fit-dots", choices=["calib+val", "calib"], default="calib+val")
    ap.add_argument("--snap-cm", type=float, default=1.5)
    ap.add_argument("--smooth", type=int, default=3, help="running median over this many samples")
    a = ap.parse_args()
    res = Path(a.results)
    models = a.models or [best_model(res)]
    if models[0] is None:
        raise SystemExit("Run 02_evaluate.py first (to choose the model), or give --models.")
    sessions = [s for s in find_sessions(a.data) if s.web_phases]
    if not sessions:
        raise SystemExit(f"No sessions with a web page task in {a.data}/")
    for page in sorted({w.page for s in sessions for w in s.web_phases}):
        d = ROOT / "webapps" / page
        if not (d / a.labels).exists():
            how = (f"Label the page first: python pipelines/04_label_page.py --page {page}" if a.labels == "labels_llm.csv"
                   else "A person fills labels_human_TEMPLATE.csv by hand (webapps/ANNOTATION_GUIDE.md) and saves it under this name")
            print(f"[web] {page}: {d / a.labels} missing. {how}")
            continue
        if a.labels == "labels_llm.csv" or not (d / "labels_llm.csv").exists():
            labels = pd.read_csv(d / a.labels, dtype={"key": str})
        else:
            # a person's file has only the role: options and attributes come from the LLM file
            llm = pd.read_csv(d / "labels_llm.csv", dtype={"key": str})
            labels = read_label_file(d / a.labels, llm)[["key", "role"]]
            llm = llm.set_index("key")
            for c in ("option", "attribute", "meaning"):
                if c not in labels:
                    labels[c] = labels.key.map(llm[c])
            print(f"[web] {page}: roles from {a.labels}, options and attributes from labels_llm.csv")
        labels["role"] = labels.role.fillna("other").astype(str).str.strip()
        for c in ("option", "attribute"):
            labels[c] = labels[c].where(labels[c].notna(), None)
        inv = json.loads((d / "inventory.json").read_text(encoding="utf-8")) if (d / "inventory.json").exists() else None
        out = res / "web" / page
        out.mkdir(parents=True, exist_ok=True)
        all_s = []
        for s in sessions:
            if not any(w.page == page for w in s.web_phases):
                continue
            for key in models:
                if not (s.features_dir / f"web_{key}.npz").exists():
                    print(f"[web] {s.sid}: no web output for {key} - run: python pipelines/01_extract.py --web --models {key} --stride 3")
                    continue
                mc = calibrate(s, key, a.fit_dots)
                if mc is None:
                    continue
                df = samples_for(s, key, mc, labels, a.snap_cm, a.smooth)
                if not df.empty:
                    ok = (df.status == "ok").mean()
                    print(f"[web] {s.sid}: {key}: {len(df)} samples, {ok:.0%} usable, "
                          f"{(df.hit == 'strict').mean():.0%} on an element, {(df.hit == 'snapped').mean():.0%} snapped")
                    all_s.append(df)
        if not all_s:
            continue
        smp = pd.concat(all_s, ignore_index=True)
        smp.drop(columns=[c for c in smp.columns if c.startswith("area_")]).to_csv(out / "samples.csv", index=False)
        main_m = models[0]
        roles = sorted(set(labels.role) | {"whitespace"})
        per_role = participant_table(smp, "role", roles)
        per_role.to_csv(out / "per_participant_roles.csv", index=False)
        m0 = per_role[per_role.model == main_m]
        gm = group_means(m0, "role")
        n_people = m0.participant.nunique()
        md = [f"# Attention on the web page: {page}\n\n",
              f"Model: **{INFOS[main_m].name}**, calibrated per person on {a.fit_dots.replace('+', ' + ')} dots. "
              f"{n_people} participant(s). Hits: inside an element, or within {a.snap_cm} cm of one. "
              f"Samples while the page was scrolling are left out. Means over participants with 95% bootstrap CI.\n\n"]
        if n_people < 5:
            md.append(f"> **Only {n_people} participant(s): the tests below need at least 5; the numbers are descriptive only.**\n\n")
        q = smp[smp.model == main_m]
        md.append("## Data quality\n\n| Phase | Samples | Usable | No gaze | Scrolling | Off screen | On an element | Snapped | Whitespace |\n|---|---|---|---|---|---|---|---|---|\n")
        for ph, g in q.groupby("phase"):
            md.append(f"| {PHASE_NAMES.get(ph, ph)} | {len(g)} | {(g.status == 'ok').mean():.0%} | {(g.status == 'no_gaze').mean():.0%} | "
                      f"{(g.status == 'scrolling').mean():.0%} | {(g.status == 'off_screen').mean():.0%} | {(g.hit == 'strict').mean():.0%} | "
                      f"{(g.hit == 'snapped').mean():.0%} | {((g.status == 'ok') & (g.hit == 'none')).mean():.0%} |\n")

        md.append("\n## Interface roles\n\n| Phase | Role | Viewing time | 95% CI | Never looked | First look (s, median) | Visits | Attention per area |\n|---|---|---|---|---|---|---|---|\n")
        for _, r in gm.sort_values(["phase", "mean"], ascending=[True, False]).iterrows():
            md.append(f"| {PHASE_NAMES.get(r.phase, r.phase)} | {r.role.replace('_', ' ')} | {pct(r['mean'])} | {pct(r.ci_low)} to {pct(r.ci_high)} | "
                      f"{r.never_looked:.0%} | {num(r.first_look_s, '.1f')} | {r.visits:.1f} | {num(r.get('attention_index', np.nan))} |\n")
        md.append("\n*Attention per area*: share of viewing time divided by the share of the visible screen area the role "
                  "occupied; above 1 = looked at more than its size predicts.\n\n![roles](fig_roles.png)\n\n![attention per area](fig_attention_index.png)\n\n")

        fg = free_vs_goal(m0, "role")
        if not fg.empty:
            md.append("## Free viewing vs task (which roles gain attention when people have a goal)\n\n| Role | Free | Task | Difference | n | p (Holm) |\n|---|---|---|---|---|---|\n")
            for _, r in fg.iterrows():
                md.append(f"| {r.role.replace('_', ' ')} | {pct(r.free)} | {pct(r.goal)} | {r['diff']:+.1%} | {r.n} | {num(r.p_holm, '.3g')} |\n")
            md.append("\n*Wilcoxon signed-rank test per role across participants (needs 5 or more), Holm-adjusted.*\n\n")

        # below the fold
        bf = q[q.status == "ok"].groupby(["participant", "phase"]).below_fold.mean().reset_index()
        md.append("## Below the fold\n\n| Phase | Viewing time on content below the first screen | 95% CI |\n|---|---|---|\n")
        for ph, g in bf.groupby("phase"):
            lo, hi = bootstrap_ci(g.below_fold)
            md.append(f"| {PHASE_NAMES.get(ph, ph)} | {pct(g.below_fold.mean())} | {pct(lo)} to {pct(hi)} |\n")

        # options and choice prediction
        options = sorted(labels.option.dropna().unique())
        if options:
            po = participant_table(q, "option", options)
            po.to_csv(out / "per_participant_options.csv", index=False)
            goal = po[po.phase == "goal"]
            choices = {s.meta["participant"]: w.choice for s in sessions for w in s.web_phases if w.name == "goal" and w.page == page}
            md.append("\n## Options and the choice\n\n| Participant | Chosen | Most viewed | Viewing time per option |\n|---|---|---|---|\n")
            hits = []
            for pid, g in goal.groupby("participant"):
                top = g.loc[g.dwell_share.idxmax(), "option"] if g.dwell_share.max() > 0 else None
                ch = choices.get(pid)
                if ch:
                    hits.append(top == ch)
                md.append(f"| {pid} | {ch or 'none (time out)'} | {top} | " + ", ".join(f"{r.option} {r.dwell_share:.0%}" for _, r in g.iterrows()) + " |\n")
            if hits:
                k, n = int(sum(hits)), len(hits)
                p = stats.binomtest(k, n, 1 / len(options), alternative="greater").pvalue
                md.append(f"\nThe most viewed option was the chosen one for **{k} of {n}** participants "
                          f"(chance {1 / len(options):.0%}; one-sided binomial p = {p:.3g}).\n")

        # stated importance vs gaze
        attrs = sorted(labels.attribute.dropna().unique())
        qs = {s.meta["participant"]: s.questionnaire["answers"] for s in sessions if s.questionnaire and s.questionnaire.get("page") == page}
        if attrs and qs:
            pa = participant_table(q[q.phase == "goal"], "attribute", attrs)
            rhos = []
            for pid, g in pa.groupby("participant"):
                if pid not in qs:
                    continue
                stated = g.attribute.map(qs[pid])
                ok = stated.notna()
                if ok.sum() >= 4 and stated[ok].nunique() > 1 and g.dwell_share[ok].nunique() > 1:
                    rhos.append(stats.spearmanr(stated[ok], g.dwell_share[ok]).statistic)
            md.append("\n## What people said mattered vs where they looked (task)\n\n")
            if rhos:
                p = stats.wilcoxon(rhos, alternative="greater").pvalue if len(rhos) >= 5 else np.nan
                md.append(f"Spearman correlation per participant between the questionnaire rating of each attribute and the viewing "
                          f"time on elements about it: median **rho = {np.median(rhos):.2f}** (n = {len(rhos)}; one-sided Wilcoxon "
                          f"rho > 0: p = {num(p, '.3g')}).\n")
            else:
                md.append("*Not enough rated attributes with labelled elements to compute.*\n")

        # robustness: do the conclusions depend on the tracker?
        if len(models) > 1:
            md.append("\n## Does the result depend on the gaze model?\n\n| Phase | Model | Spearman rho of role ranking vs main model |\n|---|---|---|\n")
            for ph in PHASES:
                base = per_role[(per_role.model == main_m) & (per_role.phase == ph)].groupby("role").dwell_share.mean()
                for m in models[1:]:
                    other = per_role[(per_role.model == m) & (per_role.phase == ph)].groupby("role").dwell_share.mean()
                    k = base.index.intersection(other.index)
                    if len(k) > 2:
                        md.append(f"| {PHASE_NAMES[ph]} | {INFOS[m].name} | {stats.spearmanr(base[k], other[k]).statistic:.2f} |\n")

        md.append("\n## LLM labels vs human labels\n\n")
        md += kappa_section(d, labels if a.labels == "labels_llm.csv" else pd.read_csv(d / "labels_llm.csv", dtype={"key": str}))
        md.append("\n## Where people looked on the page\n\n![free](fig_page_free.png) ![task](fig_page_goal.png)\n")
        figures(out, gm, inv, q, labels)
        (out / "report.md").write_text("".join(md), encoding="utf-8")
        print(f"[web] {page}: report written to {out / 'report.md'}")


if __name__ == "__main__":
    main()