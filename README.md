# Webcam eye tracking: model comparison, ensemble, and a tracker built for the real problems

Thesis code. Records your own gaze data with two interfaces (HTML and Streamlit), runs ~5-6 gaze models on the *same* frames,
combines them, and writes a comparison report that says which model/ensemble/interface is better.

## What it does about the problems you listed

| Problem | What the code does | Where | Checked how |
|---|---|---|---|
| Low accuracy (2-5 deg) | Head-pose-normalised models, per-model calibration, robust weighted ensemble (rejects a model that goes wild), stacking ensemble, stabiliser (blink hold, spike gate, One-Euro, fixation snapping) | `calibrate.py`, `ensemble.py`, `filters.py` | simulation + real data via `evaluate.py` |
| 9-16 calibration dots | Geometric calibrator with priors: works with 1-5 dots; population prior learned from other sessions. Curve "error vs number of dots" is in the report | `calibrate.py`, `analysis.fewshot_study` | simulation; real result depends on your data |
| Calibration drift | Every click on a dot is a free calibration label: Kalman bias tracker / time-weighted affine ("implicit calibration"), plus a posture monitor suggesting a 3-dot re-check | `adapt.py`, `tracker.py` | simulation; long-session probe mode measures it on real data |
| Head movement | Head position (cm) from the face pipeline enters the geometry: gaze ray is intersected with the screen from the *current* head position | `calibrate.GeometricCalibrator` | simulation; report has error by head distance (0-2, 2-4, 4-7, >7 cm) |
| Errors growing in long recordings | Long-session **probe mode** (a dot + beep every N seconds while you work normally) gives error vs minutes; report compares static vs implicit calibration | collectors + `analysis.drift_study` | simulation; use 8-10 min on real data |

Honest limit: no webcam method reaches 0.5 deg. Realistic goal for this project: bring the typical 3-5 deg down by calibrating
properly, handling head movement and ensembling, and *measure* by how much. The report gives the numbers; do not quote
the simulation numbers in the thesis.

## Setup
```
python -m venv .venv && source .venv/bin/activate      # Python 3.10+
pip install -r requirements.txt
# L2CS-Net: pip install git+https://github.com/edavalosanaya/L2CS-Net.git@main ; put L2CSNet_gaze360.pkl in models/
```

## Workflow (same for both interfaces)
1. **Record** (do at least 6 sessions: 2-3 people x different lighting / glasses / head still vs moving; one 8-10 min long session each)
   - HTML:      `python collect.py` -> open http://localhost:8765 in Chrome. Fullscreen dots, WebGazer runs in the page too.
   - Streamlit: `streamlit run app_streamlit.py` -> tab *1 Record*. Measure the dot-area width with a ruler.
   - Use **both interfaces** for the same people; sessions are tagged `html` / `streamlit`.
2. **Extract**: `python extract.py` (or tab *2*) runs every model on every saved frame once.
3. **Compare**: `python evaluate.py` (or tab *3*) -> `results/report.md`, CSVs and plots. `--interface html|streamlit`, `--fast`.
4. **Live use**: `python live.py --screen-cm 34.5x19.4 --dist-cm 60 --calib-dots 5` (calibrate, validate, track; clicks keep it calibrated).

The report ends with an automatic *Conclusions* section built only from the tables: best single model, best ensemble (with
significance), calibration-dots needed, head-movement effect, drift with/without implicit calibration, and HTML vs Streamlit.

## Choosing HTML vs Streamlit
Both write the same data format. The report's *Interface comparison* compares click error and click-to-dot offset for sessions
from each interface (Mann-Whitney). Differences are expected from: HTML dots fill the screen and frames are taken around the click
in the browser (low latency); Streamlit records frames *before* the rerun that follows a click (more latency) and the dot area is
smaller. Interface and participant/conditions are confounded unless the same people use both, so record both for the same people.

## Models
l2cs, unigaze, ethxgaze, mpiifacegaze (ptgaze), eyetrax (frame models, `gazelab/models.py`), webgazer (browser, one value per click).
GMGaze, CapStARE and WebEyeTrack are not included (no verified released code/weights when this was written); add a class with
`extract(ctx)` and register it in `build_extractors`.

## Tested vs not tested (read this)
Tested here (synthetic physics-based sessions, no webcam, no GPU, no model weights, no internet):
calibrators, ensembles, tracker (drift/head/stabiliser), analysis + report + plots, `collect.py` endpoints, Streamlit **Extract/Results**
tabs (`tests/test_streamlit.py`), recorder module, `live.py` loop with fake camera/models (`tests/test_live.py`), HTML collector JS syntax.

**Not tested - you must try these first:** the real model extractors (UniGaze/L2CS/EyeTrax loading, preprocessing, sign conventions;
`GEO_HINTS` in `models.py` is where to flip a convention if a model's error is mirrored), the HTML page in a real browser with
WebGazer, the Streamlit **Record** tab with a real camera (WebRTC + click component; the fragment-based probe wait screen especially),
and every accuracy number on real people. Run 1 session of each interface and check `data/<session>/frames` and the report before
recording everything.

## Tests
```
python tests/test_geometry.py; python tests/test_tracking.py; python tests/test_combined.py
python tests/test_pipeline.py; python tests/test_live.py
python tests/test_streamlit.py        # needs streamlit packages
```
