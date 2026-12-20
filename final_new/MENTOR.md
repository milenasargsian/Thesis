# For the reviewer: how to check this study

**Webcam gaze + LLM + attention analytics on web pages** (master's thesis).

- **Study 1:** six webcam gaze models (L2CS-Net, UniGaze, ETH-XGaze, WebEyeTrack, EyeTrax,
  GazeTracking) run on the same video frames. They are calibrated the same way on 9 dots, tested on
  16 other dots that need no clicks (a letter appears in the dot, the participant presses it), and
  checked for drift with dots during the session. The best 2–3 are also combined.
- **Study 2:** in the same session, the participant views a web page freely for 60 s, then does a
  task on it (choose a laptop). A local LLM (Qwen 2.5 7B through Ollama) labels every page element
  with a general interface role (heading, price, image, button, ad, ...). Gaze samples from the best
  model are matched to the element on screen at that moment, scrolling included. Attention is then
  measured per element and per role, comparably across different web apps.

Everything is in `README.md`; this page is the short route. There are three levels of checking,
each independent of the others.

## A. Read the results (5 minutes)

- `results/report.md`: Study 1, the model comparison, fusion and statistics, with figures
- `results/web/laptops/report.md`: Study 2, attention per interface role, free viewing vs task,
  choice prediction, LLM vs human labels, with figures
- `webapps/laptops/labels_llm.csv`: what the LLM made of each element of the page
- `webapps/laptops/index.html`: the page the participants saw (opens in any browser)

## B. Re-run the analysis yourself (about 15 minutes, no webcam, no gaze models)

The `data/` folder holds every session **without the face video**: the event log, the settings and
the six models' outputs per frame (`features/`). Steps 2, 3 and 5 need only these, so the analysis
can be recomputed with a small install. Python 3.10, 3.11 or 3.12.

Windows (PowerShell), in the `gaze-thesis` folder:
```
py -3.11 -m venv .venv-check
.venv-check\Scripts\Activate.ps1
pip install -r requirements-analysis.txt
python -m pytest -q tests
python pipelines/02_evaluate.py --results results_check
python pipelines/03_report.py --results results_check
python pipelines/05_web_report.py --results results_check --models unigaze eyetrax
```
macOS / Linux: the same, with `python3.11 -m venv .venv-check` and `source .venv-check/bin/activate`.

The new reports are in `results_check/`; they should match `results/`. Things worth changing to see
how robust the results are (each is an option of the step):

| Question | Option |
|---|---|
| Is calibrating the angle models by geometry better than plain regression? | `02_evaluate.py --angle-calibration regression` |
| Does combining 3 models instead of 2 change anything? | `03_report.py --k 3` |
| Do the attention results depend on the gaze model? | `05_web_report.py --models eyetrax unigaze` (other main model) |
| How sensitive are they to the snapping distance? | `05_web_report.py --snap-cm 0` (strict hits only) or `--snap-cm 2.5` |
| Fewer calibration dots for the web analysis? | `05_web_report.py --fit-dots calib` |

## C. Run the whole system on your own computer (1–2 hours, mostly installing)

Follow `README.md` from section 2 (install, model weights, `tools/check_models.py`), record
yourself (section 4, step 5: about 15 minutes with the web page task), then steps 6–12. This also
re-runs the gaze models on your own video, and the LLM labelling (`04_label_page.py`, needs Ollama),
so every part of the chain is checked.

## Where each method is in the code

| Method | File |
|---|---|
| Recording, dots, letter task, web page phases, questionnaire | `apps/collector/static/index.html`, `apps/collector/server.py` |
| Logging page elements and their screen positions while scrolling | `apps/collector/static/webtask.js` |
| The six models (one file each) | `gazecore/models/` |
| Calibration (geometric correction for angle models, ridge mapping for the others) | `gazecore/calibration.py`, `gazecore/sessioncal.py` |
| Accuracy, precision, drift | `gazecore/metrics.py` |
| Fusion (average, inverse-error weights, network tested on unseen people) | `gazecore/fusion.py`, `pipelines/03_report.py` |
| Statistics (bootstrap CI, Friedman, Wilcoxon with Holm) | `gazecore/stats.py` |
| LLM labelling prompt and checks | `pipelines/04_label_page.py` |
| Gaze to page element, attention measures | `pipelines/05_web_report.py` |

## Open points the author knows about

- Few participants so far; the statistics need at least 5 different people (the reports say when
  they fall back to descriptive numbers).
- Webcam accuracy is about 2–4° (2–4 cm on a laptop screen), so attention is analysed per element
  and per role, not per word.
- Model choice for Study 2 uses not only accuracy but also how evenly a model gives output across the
  screen (`tools/coverage_by_row.py`): WebEyeTrack and GazeTracking lose more frames when people
  look low on the screen, which would undercount the lower part of the page.
- The LLM labels are checked against two people's independent labels (`labels_human1.csv`,
  `labels_human2.csv`, Cohen's kappa in the Study 2 report).
