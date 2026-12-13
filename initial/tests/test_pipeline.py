"""End-to-end test of the analysis on synthetic sessions (no GPU, weights or webcam):
calibrators, ensembles, few-point calibration, head movement, drift over time, stabiliser, interface comparison,
CLI output.     python tests/test_pipeline.py
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import Thesis.initial.tests.make_sessions as ms  # noqa: E402

ms.use_ridge_for_eyetrax()
import Thesis.initial.evaluate as ev  # noqa: E402
from Thesis.initial.gazelab import analysis as an  # noqa: E402
from Thesis.initial.gazelab.data import CALIB_SUBSETS, load_all  # noqa: E402

pd.set_option("display.width", 200)


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        ms.make_sessions(root)
        ds = load_all(root)
        assert len(ds) == 6 and {"webgazer", "unigaze", "eyetrax"} <= set(ds[0].F)
        assert {d.interface for d in ds} == {"html", "streamlit"}
        models = sorted(set.intersection(*[set(d.F) for d in ds]))
        res = an.analyse(ds, models)
        s = res.summary.set_index("method")
        print(s[["mean_cm", "median_cm", "jitter_cm", "frames_with_output_%"]].round(2))

        # --- accuracy ranking and ensembles
        assert s.loc["unigaze", "mean_cm"] < s.loc["mpiifacegaze", "mean_cm"] < s.loc["webgazer", "mean_cm"]
        assert res.best_single == "unigaze"
        assert s.loc["ens_robust", "mean_cm"] < s.loc["ens_mean", "mean_cm"], "weights + outlier rejection must beat the plain mean"
        assert s.loc["ens_stack", "mean_cm"] < s.loc["ens_mean", "mean_cm"]
        assert s.loc["ens_stack", "frames_with_output_%"] > 90, "stack rows must count their frames"
        assert np.isnan(s.loc["webgazer", "jitter_cm"])
        assert res.primary_kind == "geometric"

        # --- the head-aware calibrator against the baseline, by head distance from the calibration position
        h = res.head[(res.head.method == "ens_robust")].pivot_table(index="bin", columns="kind", values="mean_cm")
        print(h.round(2))
        far = ">7 cm"
        assert far in h.index and h.loc[far, "ridge"] > 2 * h.loc[far, "geometric"], "head-aware calibrator must win when the head moves"
        assert h.loc["0-2 cm", "geometric"] < 1.5

        # --- few calibration dots
        f = res.fewshot[res.fewshot.method == "ens_robust"].pivot(index="n_points", columns="kind", values="mean_cm")
        print(f.round(2))
        assert f.loc[3, "geometric"] < f.loc[3, "ridge"]
        assert f.loc[2, "geometric"] < 2.5 and f.loc[1, "geometric"] < 3.5
        assert f.loc[1, "geometric_pop"] <= f.loc[1, "geometric"] + 0.3
        assert np.isnan(f.loc[1, "ridge"]) or f.loc[1, "ridge"] > f.loc[1, "geometric"], "ridge cannot be fitted from <3 dots"
        t3 = an.run_study(ds, models, "geometric", CALIB_SUBSETS[3], with_stack=False, phases=("test",)).groupby("method").err_cm.mean()
        assert abs(t3["ens_weighted"] - t3["ens_mean"]) < 1e-9, "with 3 dots no CV weights exist -> equal weights"

        # --- drift over a long session
        d = res.drift_sum[res.drift_sum.method == "ens_robust"].set_index("mode")
        print(d.round(2))
        assert d.loc["none", "slope_cm_per_10min"] > 0.3, "static calibration must drift in the simulation"
        assert d.loc["bias", "last_third_cm"] < 0.75 * d.loc["none", "last_third_cm"], "implicit calibration must remove most drift"
        assert d.loc["bias", "slope_cm_per_10min"] < d.loc["none", "slope_cm_per_10min"]

        # --- stabiliser and interface comparison
        fl = res.filtering.set_index("variant")
        assert fl.loc["stabilised", "jitter_cm"] < 0.7 * fl.loc["raw per-frame", "jitter_cm"]
        assert len(res.interface) == 2 and {"html", "streamlit"} == set(res.interface.interface)
        assert "Best single model" in res.verdict and "Head movement" in res.verdict and "Drift" in res.verdict and "Interface" in res.verdict
        print("\n" + res.verdict)

        # --- CLI: report, tables and figures; interface filter
        out = root / "res"
        sys.argv = ["evaluate.py", "--data", str(root), "--out", str(out)]
        ev.main()
        for name in ["report.md", "summary.csv", "accuracy_bar.png", "error_cdf.png", "calibration_points.png", "head_movement.png",
                     "drift_over_time.png", "by_condition.png", "pred_vs_target.png", "interface.png", "interface_comparison.csv"]:
            assert (out / name).exists(), name
        assert "Conclusions" in (out / "report.md").read_text()
        sys.argv = ["evaluate.py", "--data", str(root), "--out", str(root / "res_html"), "--interface", "html", "--fast"]
        ev.main()
        assert (root / "res_html" / "report.md").exists()
    print("\nPIPELINE TESTS PASSED")


if __name__ == "__main__":
    main()
