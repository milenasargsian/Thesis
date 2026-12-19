# Gaze model comparison

11 participant(s). Calibration: 9 dots; test: 16 different dots; drift: probe dots over the session. Errors in degrees of visual angle; each participant averaged first; 95% bootstrap CI over participants.

## Six models

| Model | Accuracy (°) | 95% CI low | 95% CI high | Raw (°) | Precision S2S (°) | Face found | ms / frame | Drift (°/min) | Calib. CV (°) |
|---|---|---|---|---|---|---|---|---|---|
| WebEyeTrack | 4.00 | 3.12 | 4.91 | 4.92 | 4.16 | 78% | 95 | +0.303 | 7.56 |
| UniGaze (b16_joint) | 4.08 | 3.45 | 4.74 | 6.11 | 4.18 | 100% | 295 | +0.006 | 5.58 |
| ETH-XGaze (ptgaze) | 4.33 | 3.61 | 5.05 | 7.52 | 5.06 | 100% | 57 | +0.261 | 5.85 |
| L2CS-Net | 4.99 | 4.29 | 5.63 | 12.96 | 4.43 | 100% | 426 | +0.287 | 6.93 |
| EyeTrax | 5.94 | 4.30 | 7.55 | – | 2.54 | 78% | 14 | +1.648 | 6.96 |
| GazeTracking (+MediaPipe face box) | 6.03 | 4.56 | 7.79 | – | 5.86 | 47% | 102 | -0.244 | 9.71 |

*Raw*: the same accuracy measure without calibration (angle models: their gaze ray meets the screen; WebEyeTrack: its own screen point). Models without a raw output show –.

![accuracy](fig_accuracy.png)

![raw vs calibrated](fig_raw_vs_calibrated.png)

![drift](fig_drift.png)

## Fusion (top-3: UniGaze (b16_joint), ETH-XGaze (ptgaze), L2CS-Net)

| Method | Error (°) | 95% CI low | 95% CI high | Participants |
|---|---|---|---|---|
| Oracle (upper bound) | 3.29 | 2.76 | 3.82 | 11 |
| UniGaze (b16_joint) | 4.08 | 3.45 | 4.74 | 11 |
| Inverse-error weights | 4.18 | 3.53 | 4.79 | 11 |
| Plain average | 4.28 | 3.62 | 4.88 | 11 |
| ETH-XGaze (ptgaze) | 4.33 | 3.61 | 5.05 | 11 |
| Fusion network | 4.50 | 3.65 | 5.40 | 11 |
| L2CS-Net | 4.99 | 4.29 | 5.63 | 11 |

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
                 eyetrax vs webeyetrack            median diff +1.53  p = 0.08203
            gazetracking vs webeyetrack            median diff +1.54  p = 0.08203
                ethxgaze vs l2cs                   median diff -0.50  p = 0.1074
            gazetracking vs unigaze                median diff +1.77  p = 0.1074
                ethxgaze vs eyetrax                median diff -2.80  p = 0.123
                 eyetrax vs unigaze                median diff +2.32  p = 0.123
            gazetracking vs l2cs                   median diff +0.92  p = 0.4512
                    l2cs vs webeyetrack            median diff +0.77  p = 0.5039
                 eyetrax vs l2cs                   median diff +0.78  p = 0.6543
                ethxgaze vs unigaze                median diff +0.06  p = 1
                 eyetrax vs gazetracking           median diff -0.54  p = 1
                ethxgaze vs webeyetrack            median diff -0.01  p = 1
                 unigaze vs webeyetrack            median diff +0.19  p = 1

## Fusion of top-3 models (unigaze, ethxgaze, l2cs; chosen by calibration CV error)
  'Best single model' = unigaze: best calibration CV error, chosen before looking at test dots.
  Fusion network < UniGaze (b16_joint)?  median diff +0.64 deg, one-sided Wilcoxon p = 0.9126
  Inverse-error weights < UniGaze (b16_joint)?  median diff +0.07 deg, one-sided Wilcoxon p = 0.8398
  Plain average < UniGaze (b16_joint)?  median diff +0.33 deg, one-sided Wilcoxon p = 0.9126

## H6: disagreement vs error
  Spearman rho per participant: median +0.25 (n = 11); one-sample Wilcoxon rho > 0: p = 0.02637
```
