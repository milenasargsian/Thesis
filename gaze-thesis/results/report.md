# Gaze model comparison

2 participant(s). Calibration: 9 dots; test: 16 different dots; drift: probe dots over the session. Errors in degrees of visual angle; each participant averaged first; 95% bootstrap CI over participants.

**Warning:** several sessions have the same participant ID (p01: p01_20261209_004545, p01_20261209_234244). They are counted as different people, which overstates the evidence. Move pilot sessions out of the data folder, or give every person their own ID.

## Six models

| Model | Accuracy (°) | 95% CI low | 95% CI high | Raw (°) | Precision S2S (°) | Face found | ms / frame | Drift (°/min) | Calib. CV (°) |
|---|---|---|---|---|---|---|---|---|---|
| WebEyeTrack | 2.64 | 1.38 | 3.90 | 6.22 | 2.31 | 73% | 158 | -0.156 | 3.94 |
| EyeTrax | 3.30 | 1.73 | 4.87 | – | 1.84 | 77% | 25 | +2.940 | 2.64 |
| UniGaze (b16_joint) | 3.51 | 2.35 | 4.67 | 3.50 | 2.16 | 100% | 558 | -0.080 | 4.60 |
| L2CS-Net | 3.70 | 2.80 | 4.60 | 5.37 | 2.65 | 100% | 802 | +0.987 | 5.42 |
| ETH-XGaze (ptgaze) | 3.79 | 2.85 | 4.73 | 3.85 | 3.00 | 100% | 111 | +0.206 | 5.24 |
| GazeTracking | 7.98 | 2.17 | 13.80 | – | 7.79 | 50% | 197 | +1.691 | 5.23 |

*Raw*: the same accuracy measure without calibration (angle models: their gaze ray meets the screen; WebEyeTrack: its own screen point). Models without a raw output show –.

![accuracy](fig_accuracy.png)

![raw vs calibrated](fig_raw_vs_calibrated.png)

![drift](fig_drift.png)

## Fusion (top-3: EyeTrax, WebEyeTrack, UniGaze (b16_joint))

*Fusion network needs at least 3 participants (it is always tested on a person it was not trained on); skipped.*

| Method | Error (°) | 95% CI low | 95% CI high | Participants |
|---|---|---|---|---|
| Oracle (upper bound) | 1.82 | 1.02 | 2.63 | 2 |
| WebEyeTrack | 2.64 | 1.38 | 3.90 | 2 |
| EyeTrax | 3.30 | 1.73 | 4.87 | 2 |
| UniGaze (b16_joint) | 3.51 | 2.35 | 4.67 | 2 |
| Plain average | 3.67 | 2.59 | 4.76 | 2 |
| Inverse-error weights | 3.81 | 2.73 | 4.90 | 2 |

![fusion](fig_fusion.png)

![disagreement](fig_disagreement.png)

## Statistics

```
# Statistics

Units: test dots (fewer than 5 participants, so dots are the units; this overstates certainty)

## Six models (H5, part 1)
Paired comparison: 31 units x 6 methods.
Friedman chi2(5) = 19.68, p = 0.001434, Kendall's W = 0.127
Pairwise Wilcoxon signed-rank, Holm-adjusted p (* = p < .05):
            gazetracking vs webeyetrack            median diff +2.57  p = 0.0005355 *
                 eyetrax vs gazetracking           median diff -2.09  p = 0.007576 *
                ethxgaze vs webeyetrack            median diff +1.16  p = 0.02231 *
                 eyetrax vs l2cs                   median diff -0.57  p = 0.04632 *
            gazetracking vs unigaze                median diff +1.68  p = 0.07304
                ethxgaze vs gazetracking           median diff -1.08  p = 0.09148
            gazetracking vs l2cs                   median diff +1.61  p = 0.1053
                    l2cs vs webeyetrack            median diff +1.59  p = 0.1053
                ethxgaze vs eyetrax                median diff +1.08  p = 0.1053
                 unigaze vs webeyetrack            median diff +0.26  p = 0.3162
                 eyetrax vs unigaze                median diff -0.92  p = 0.4513
                ethxgaze vs unigaze                median diff +0.60  p = 0.7816
                    l2cs vs unigaze                median diff +0.15  p = 1
                 eyetrax vs webeyetrack            median diff +0.24  p = 1
                ethxgaze vs l2cs                   median diff -0.36  p = 1

## Fusion of top-3 models (eyetrax, webeyetrack, unigaze; chosen by calibration CV error)
  'Best single model' = eyetrax: best calibration CV error, chosen before looking at test dots.
  Inverse-error weights < EyeTrax?  median diff +0.76 deg, one-sided Wilcoxon p = 0.9307
  Plain average < EyeTrax?  median diff +0.86 deg, one-sided Wilcoxon p = 0.9356

## H6: disagreement vs error
  Spearman rho per participant: median +0.02 (n = 2); one-sample Wilcoxon rho > 0: p = nan
```
