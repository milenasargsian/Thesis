# Gaze model comparison

12 participant(s). Calibration: 9 dots; test: 16 different dots; drift: probe dots over the session. Errors in degrees of visual angle; each participant averaged first; 95% bootstrap CI over participants.

## Six models

| Model | Accuracy (°) | 95% CI low | 95% CI high | Raw (°) | Precision S2S (°) | Face found | ms / frame | Drift (°/min) | Calib. CV (°) |
|---|---|---|---|---|---|---|---|---|---|
| WebEyeTrack | 3.85 | 3.02 | 4.74 | 4.95 | 4.08 | 78% | 102 | +0.268 | 7.24 |
| UniGaze (b16_joint) | 4.20 | 3.56 | 4.83 | 6.18 | 3.99 | 100% | 317 | +0.018 | 6.03 |
| ETH-XGaze (ptgaze) | 4.48 | 3.74 | 5.18 | 7.41 | 4.88 | 100% | 61 | +0.272 | 6.31 |
| L2CS-Net | 4.98 | 4.29 | 5.63 | 13.00 | 4.43 | 100% | 426 | +0.286 | 6.94 |
| EyeTrax | 5.75 | 4.28 | 7.33 | – | 2.50 | 78% | 14 | +1.486 | 6.69 |
| GazeTracking | 5.89 | 4.55 | 7.56 | – | 6.10 | 45% | 98 | -0.177 | 9.41 |

*Raw*: the same accuracy measure without calibration (angle models: their gaze ray meets the screen; WebEyeTrack: its own screen point). Models without a raw output show –.

![accuracy](fig_accuracy.png)

![raw vs calibrated](fig_raw_vs_calibrated.png)

![drift](fig_drift.png)

## Fusion (top-2: UniGaze (b16_joint), ETH-XGaze (ptgaze))

| Method | Error (°) | 95% CI low | 95% CI high | Participants |
|---|---|---|---|---|
| Oracle (upper bound) | 3.77 | 3.14 | 4.39 | 12 |
| UniGaze (b16_joint) | 4.20 | 3.56 | 4.83 | 12 |
| Inverse-error weights | 4.24 | 3.58 | 4.88 | 12 |
| Plain average | 4.27 | 3.59 | 4.90 | 12 |
| ETH-XGaze (ptgaze) | 4.48 | 3.74 | 5.18 | 12 |
| Fusion network | 4.84 | 3.98 | 5.82 | 12 |

![fusion](fig_fusion.png)

![disagreement](fig_disagreement.png)

## Statistics

```
# Statistics

Units: participants

## Six models (H5, part 1)
Paired comparison: 10 units x 6 methods.
Friedman chi2(5) = 24.23, p = 0.0001962, Kendall's W = 0.485
Pairwise Wilcoxon signed-rank, Holm-adjusted p (* = p < .05):
                    l2cs vs unigaze                median diff +0.78  p = 0.05859
                ethxgaze vs gazetracking           median diff -1.23  p = 0.08203
                 eyetrax vs webeyetrack            median diff +1.52  p = 0.08203
            gazetracking vs webeyetrack            median diff +1.54  p = 0.08203
                ethxgaze vs l2cs                   median diff -0.50  p = 0.1074
            gazetracking vs unigaze                median diff +1.76  p = 0.1074
                ethxgaze vs eyetrax                median diff -2.79  p = 0.123
                 eyetrax vs unigaze                median diff +2.30  p = 0.123
            gazetracking vs l2cs                   median diff +0.91  p = 0.4512
                    l2cs vs webeyetrack            median diff +0.77  p = 0.5039
                 eyetrax vs l2cs                   median diff +0.77  p = 0.6543
                ethxgaze vs unigaze                median diff +0.05  p = 1
                 eyetrax vs gazetracking           median diff -0.54  p = 1
                ethxgaze vs webeyetrack            median diff -0.00  p = 1
                 unigaze vs webeyetrack            median diff +0.19  p = 1

## Fusion of top-2 models (unigaze, ethxgaze; chosen by calibration CV error)
  'Best single model' = unigaze: best calibration CV error, chosen before looking at test dots.
  Fusion network < UniGaze (b16_joint)?  median diff +0.61 deg, one-sided Wilcoxon p = 0.9243
  Inverse-error weights < UniGaze (b16_joint)?  median diff +0.05 deg, one-sided Wilcoxon p = 0.6333
  Plain average < UniGaze (b16_joint)?  median diff +0.06 deg, one-sided Wilcoxon p = 0.7153

## H6: disagreement vs error
  Spearman rho per participant: median +0.06 (n = 12); one-sample Wilcoxon rho > 0: p = 0.2593
```
