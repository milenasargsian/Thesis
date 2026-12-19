# Gaze Thesis: webcam gaze + LLM + attention analytics on web pages

Two studies, one recording session per participant:

- **Study 1: which webcam gaze model works best?** The participant looks at dots; six gaze models
  run on the same video frames; each is measured the standard way (accuracy, precision, drift); the
  best 2–3 are combined.
- **Study 2: what do people pay attention to on a web page?** In the same session the participant
  views a web page freely, then uses it for a task. An LLM reads the page's elements and labels each
  with a general interface role (heading, price, image, button, ad, ...). The best gaze model from
  Study 1 maps every gaze sample to the element under it, so attention is measured per element and
  per role, in a way that compares across different web apps.

```
 record (browser + webcam)      01_extract       02_evaluate       03_report          Study 1
 dots + letter task         ->  6 models on  ->  calibrate each ->  compare models,
 + web page (free, task)        the dot frames   model per person   fusion, statistics
 + questionnaire
                                01_extract --web                  05_web_report      Study 2
 inventory (once per page)  ->  best model(s) on the web frames ->  gaze -> element ->
 04_label_page: LLM labels                                          attention per role
```

---

## 1. The six models

| Model | What it outputs | How it works | Trained on | Speed on a laptop CPU* |
|---|---|---|---|---|
| **L2CS-Net** | gaze angles | ResNet-50 on the face | Gaze360 | ~200 ms |
| **UniGaze** (B-16) | gaze angles | vision transformer, large-scale pre-training | several gaze datasets | ~215 ms |
| **ETH-XGaze** (ptgaze) | gaze angles | ResNet-18 on a head-pose-normalised face | ETH-XGaze | ~36 ms |
| **WebEyeTrack** | a screen point | small CNN on the eye region + head vector | MPIIFaceGaze | ~38 ms |
| **EyeTrax** | features only | MediaPipe eye/iris landmarks + regression | nothing (calibration) | ~8 ms |
| **GazeTracking** | features only | dlib landmarks + pupil thresholding (no deep learning) | nothing (calibration) | ~26 ms |

\*Measured per frame on the test machine (CPU only). Yours will differ.

All six go through **the same calibration**, so none gets an easier procedure. GazeFormer-MoE and
CapStARE are not included: neither has published trained weights.

---

## 2. What is in the folder

```
gaze-thesis/
  README.md                this file
  requirements.txt         tested package versions (Python 3.10 or 3.11)
  apps/collector/          the recording app
    server.py              records the webcam, saves the session
    static/index.html      the page the participant sees (dots + letter task + web page task)
    static/webtask.js      logs where every element of the web page is on screen (scrolling included)
    static/inventory.html  saves a page's element list for the LLM (open /inventory)
  webapps/                 the web pages for Study 2, one folder each (index.html + config.json)
    laptops/               page 1: a laptop comparison shop (fictional)
  pipelines/               run these in order
    01_extract.py          step 1: run the models on the recorded frames (--web: the web page frames)
    02_evaluate.py         step 2: calibrate and measure each model, per participant
    03_report.py           step 3: compare all participants, fusion, statistics, report
    04_label_page.py       step 4: the LLM labels every element of a page (once per page)
    05_web_report.py       step 5: gaze -> page elements, attention per role, report
  MENTOR.md                for a reviewer: how to check the study in 5 min, 15 min or fully
  requirements-analysis.txt  small install that is enough to re-run steps 2, 3 and 5
  gazecore/                the shared library the steps use
    geometry.py            screen <-> camera coordinates, gaze rays, angles
    session.py             reads a recorded session, finds the dot time windows
    models/                one file per model, same interface
    calibration.py         model output -> screen point (same for all models)
    sessioncal.py          calibrates one model for one person (used by steps 2 and 5)
    metrics.py             accuracy, precision, drift
    fusion.py              plain average, inverse-error weights, fusion network, oracle
    stats.py               bootstrap intervals, Friedman, Wilcoxon (Holm)
  tools/check_models.py    checks that all six models load and see your face
  tests/                   unit tests + a synthetic-data generator
  models/                  put the L2CS-Net weights here (step 3 below)
  third_party/             WebEyeTrack goes here (step 2 below)
  data/                    recorded sessions (created automatically)
  results/                 tables, figures, report (created automatically)
```

---

## 3. Setup (once)

You need **Python 3.10 or 3.11**, **git**, and **Chrome or Edge**. (On 3.11, step 2 has one
extra command.)

- Windows: install Python 3.10.11 from python.org (tick "Add to PATH"). Check: `py -3.10 --version`
- macOS: `brew install python@3.10` · Linux: `sudo apt install python3.10 python3.10-venv`

### Step 1 — Create the environment

Open a terminal **in the `gaze-thesis` folder**.

Windows (PowerShell):
```powershell
py -3.10 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```
macOS / Linux:
```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```
Every later command assumes the environment is active (you see `(.venv)` at the start of the line).
Next time, only run the `activate` line.

### Step 2 — Install the packages

```bash
pip install -r requirements.txt
pip install --no-deps "gaze-tracking @ git+https://github.com/antoinelame/GazeTracking"
pip install --no-deps "l2cs @ git+https://github.com/Ahmednull/L2CS-Net"
pip install --no-deps unigaze==0.1.3
git clone https://github.com/RedForestAI/WebEyeTrack third_party/WebEyeTrack
pip install --no-deps -e third_party/WebEyeTrack/python
```

**Python 3.11 only**, once, after the lines above:
```bash
python tools/fix_webeyetrack.py
```
It rewrites three lines in WebEyeTrack that Python 3.11 refuses (default values written in an
older style). Behaviour is unchanged. Not needed on Python 3.10.

Why `--no-deps`: these four packages pin old library versions that conflict with each other
(UniGaze asks for a 2020 version of `timm`, GazeTracking for numpy 2, …). They all work with the
versions in `requirements.txt`; `--no-deps` stops pip from "fixing" them. WebEyeTrack must be
installed with `-e` (editable) so it finds its bundled model files.

### Step 3 — Download the L2CS-Net weights (manual)

The Google Drive folder linked in L2CS-Net's README no longer opens (December 2026). A copy of
the same file, `L2CSNet_gaze360.pkl` (95.8 MB), is on Hugging Face. From the `gaze-thesis` folder:

Windows PowerShell (`curl.exe`, not `curl`):
```powershell
curl.exe -L -o models\L2CSNet_gaze360.pkl https://huggingface.co/spaces/FocusGuard/final/resolve/main/checkpoints/L2CSNet_gaze360.pkl
Get-FileHash models\L2CSNet_gaze360.pkl
```
macOS / Linux:
```bash
curl -L -o models/L2CSNet_gaze360.pkl https://huggingface.co/spaces/FocusGuard/final/resolve/main/checkpoints/L2CSNet_gaze360.pkl
shasum -a 256 models/L2CSNet_gaze360.pkl
```
The checksum must be `8a7f3480d868dd48261e1d59f915b0ef0bb33ea12ea00938fb2168f212080665`
(Windows prints it in capitals; that is the same). Or open the link in a browser and save the
file into `models/`. The file is loaded with PyTorch's safe mode, which only reads numbers and
cannot run code. The weights were trained on Gaze360, whose licence allows research use only.

The other models download their own weights the first time they run (internet needed once):
UniGaze and ETH-XGaze from Hugging Face, the MediaPipe face model from Google.

### Step 4 — Check that everything works

Run from the `gaze-thesis` folder. The first should print `7 passed`; the second uses your webcam for 20 frames.

```bash
python -m pytest -q tests
python tools/check_models.py
```

**macOS:** the first time, macOS asks whether Terminal may use the camera; allow it. If you clicked
"Don't allow", turn it on in System Settings → Privacy & Security → Camera, then restart Terminal.
If an iPhone is nearby, camera 0 can be the iPhone (Continuity Camera): try `--camera 1`.
`check_models.py` prints one line per model. Every model should say `loaded` and show output on
most frames (e.g. `19/20`). If one says `NOT LOADED`, the reason is printed next to it (see
Troubleshooting). Close Zoom/Teams and other tabs that use the camera first.

**If one model shows output on few frames** (e.g. `GazeTracking 7/20`), see why:
```bash
python tools/why_missing.py --model gazetracking
```
It prints the reason per frame and saves the frames to `results/why_missing/`.

**GazeTracking says "no face" on most frames.** Its face detector (dlib) misses some faces that
MediaPipe finds. Then let it use MediaPipe's face box on those frames; its pupil method stays its
own. Set this in the terminal **before steps 4 and 6, and in every new terminal** (it is not saved):

Windows PowerShell:
```powershell
$env:GAZETRACKING_FACEBOX="mediapipe"
```
macOS / Linux:
```bash
export GAZETRACKING_FACEBOX=mediapipe
```
The results then call it "GazeTracking (+MediaPipe face box)". Use the same setting for every
participant, and say in the thesis that you used it.

---

## 4. Run the study

### Step 5 — Record each participant (~5 minutes, or ~12–15 with the web page task)

```bash
python apps/collector/server.py
```
Open **http://127.0.0.1:8000** in Chrome or Edge.

1. **Setup screen:** participant ID, screen diagonal (width/height are computed; correct them if you
   measured), eye-to-screen distance (measure it, ~60 cm), how far the webcam sits above the top
   edge of the screen (usually 0.5–1 cm on laptops). Check the camera preview: face fully visible,
   evenly lit, no window behind.
2. **Start (full screen)**. The participant then does, guided by the page:
   - **Calibration:** 9 dots. A small letter appears inside each dot; they press that letter.
   - **Test:** 16 different dots, same task. These are never used to fit anything.
   - **Longer session (drift):** 3 times: read a short text for 60 s, then 5 dots.

   With a page chosen under **Web page task** (the default when `webapps/` has one), the reading
   text is replaced by the page:
   - **Free viewing, 60 s:** the page opens; they look at it as they normally would and may scroll.
     Clicks do nothing. Then 5 dots.
   - **Task, up to 4 minutes:** the instruction from the page's `config.json` (for the laptop page:
     choose a laptop and click *Choose this laptop*). It ends with that click. Then 5 dots.
   - **Questionnaire:** how important each attribute was for their choice (1–5).

   The participant should use the mouse and wheel normally, but **not resize the window, zoom
   (Ctrl + / Ctrl −) or leave full screen**: the page layout is logged in screen pixels.
3. When the page says **Done**, the session is in `data/<participant>_<date>_<time>/`.
   **Give every person their own ID** (p01, p02, …). Test runs on yourself are pilots: before
   recording real participants, move them out of `data/`, e.g. into a `data_pilot/` folder, so they
   are not counted as extra people (`03_report.py` warns if two sessions share an ID).
   Reload the page for the next participant. Stop the server with `Ctrl+C`.

Default settings take about 5 minutes without the web page and 12–15 minutes with it. Use the
same settings for everyone.

### Step 6 — Run the models on the recordings

```bash
python pipelines/01_extract.py
```
Only frames inside the dot windows are processed (about 1,200–1,600 per participant).
**How long:** add up the `ms/frame` column of `check_models.py` and multiply by ~1,400 frames.
At 0.5 s per frame that is about 12 minutes per participant; on a slower laptop where UniGaze
alone takes ~1 s per frame, expect 40–60 minutes. To halve it, use `--stride 2` (every 2nd frame;
each dot still has ~24 frames). Use the **same `--stride` for every model of a session**. Keep the
laptop plugged in: on battery, Windows and macOS slow the CPU down.

You can split it and run the slow models overnight:

Fast models:
```bash
python pipelines/01_extract.py --models ethxgaze webeyetrack eyetrax gazetracking
```
Slow models:
```bash
python pipelines/01_extract.py --models unigaze l2cs
```
A finished model is skipped next time, so stopping (`Ctrl+C`) and restarting is safe.
Other options: `--stride 2` (every 2nd frame, half the time), `--device cuda` (NVIDIA GPU),
`--sessions p01_20261209_101500` (one session only), `--force` (redo).

**Your mentor's UniGaze model** (`unigaze_h14_cross_X`, ~630 million weights) is much slower; use
it only with a GPU. Set the variable before running, then compare it as a separate result:

Windows PowerShell:
```powershell
$env:UNIGAZE_VARIANT="unigaze_h14_cross_X"
```
macOS / Linux:
```bash
export UNIGAZE_VARIANT=unigaze_h14_cross_X
```

### Step 7 — Calibrate and measure each participant

```bash
python pipelines/02_evaluate.py
```
Steps 7 and 8 take about a minute and only read the saved model outputs, so after a code update
re-run them alone; step 6 does not need repeating.
Prints one line per participant and model, and writes `results/sessions/<participant>/`
(`summary.csv`, `dots.csv`, `predictions.csv`).

### Step 8 — Compare everyone, fusion, report

Fuse the top-3 models (default), or the top-2 with `--k 2`:
```bash
python pipelines/03_report.py
python pipelines/03_report.py --k 2
```
Open **`results/report.md`**. Everything else in `results/`:

| File | What it is |
|---|---|
| `report.md` | all tables, figures and statistics in one place |
| `models_summary.csv` | per model: accuracy (+95% CI), raw error, precision, face-found rate, speed, drift, calibration CV error |
| `fusion_summary.csv` | per fusion method: accuracy (+95% CI) |
| `fusion_per_dot.csv` | every test dot × every method, for your own analysis |
| `stats.txt` | Friedman test, pairwise Wilcoxon (Holm), H5 and H6 tests |
| `fig_accuracy.png` | accuracy per model, one dot per participant |
| `fig_raw_vs_calibrated.png` | each model as published vs after calibration |
| `fig_drift.png` | error over the session |
| `fig_fusion.png` | single models vs fusion methods |
| `fig_disagreement.png` | model disagreement vs error (H6) |

---

## 4b. Study 2: attention on the web page

Do steps 9–10 once per web page, **before** recording participants (they do not need any
recordings). Steps 11–12 come after the recordings and after step 7 (which picks the best model).

### Step 9 — Save the page's element list (once per page)

With the recording app running (step 5), open **http://127.0.0.1:8000/inventory** in the same
browser on the same laptop you record with, choose the page, click **Save element list**. The page
opens full screen for a few seconds, then `webapps/<page>/inventory.json` is saved: every visible
element with its text, tag and position. Elements that only appear when opened (the FAQ answers)
are included too.

### Step 10 — The LLM labels the elements (once per page)

The default is a free model that runs on your own laptop through **Ollama**:

1. Install Ollama from https://ollama.com/download (Windows/macOS installer). It runs in the background.
2. Download the model once (about 4.7 GB):
   ```bash
   ollama pull qwen2.5:7b
   ```
3. Label the page:
   ```bash
   python pipelines/04_label_page.py --page laptops
   ```
   About 15–40 minutes on a laptop CPU (much faster with an NVIDIA GPU). It sends the elements in
   batches of 60 and prints a line after each batch. The temperature is 0, so running it again gives
   the same labels.

It writes `webapps/<page>/labels_llm.csv`: for every element a **role** (heading, navigation,
body text, image/media, price, specification data, rating/review, button, form input, ad/promo,
fine print, other), the **option** it belongs to (which laptop), the **attribute** it is about
(price, battery life, ...) and a short **meaning**. Open it in Excel and look through it.

Other ways to run the LLM (pick one and write it in the thesis):

| Option | Command | Cost |
|---|---|---|
| Ollama, bigger model (more accurate, slower) | `ollama pull qwen2.5:14b`, then add `--model qwen2.5:14b` | free |
| Hugging Face API | set `HF_TOKEN` (your token from huggingface.co → Settings → Access Tokens), then `--backend hf` | a few cents per page; free accounts get no monthly credit |
| Any chat model by hand (e.g. Claude in your Pro account) | `--backend manual`: writes `llm_prompt.txt`; paste it into a new chat, save the JSON answer as `webapps/<page>/llm_reply.json`, run the command again | free |

**Checking the LLM against people (H1).** Step 10 also writes `labels_human_TEMPLATE.csv`. Two
people copy it to `labels_human1.csv` and `labels_human2.csv` and, without seeing the LLM's
labels or each other's, fill the `role` column with the same role names (list in the table above
and in `pipelines/04_label_page.py`). Step 12 then reports agreement and Cohen's kappa for LLM vs
each person and person vs person.

### Step 11 — Run the best model(s) on the web page frames

Use the most accurate model from step 7 (first) and optionally the second best (to check that the
conclusions do not depend on the model). Every 3rd frame (10 per second) is enough:
```bash
python pipelines/01_extract.py --web --models webeyetrack unigaze --stride 3
```
(Replace the model names with your best ones.) About 1,500–2,500 frames per participant.

### Step 12 — Attention report

```bash
python pipelines/05_web_report.py --models webeyetrack unigaze
```
Without `--models` it uses the most accurate model of step 7. Open
**`results/web/<page>/report.md`**:

| Section | What it shows |
|---|---|
| Data quality | share of samples usable, on an element, snapped, while scrolling, off screen |
| Interface roles | per role and phase: share of viewing time (95% CI), share of people who never looked, time to first look, visits, attention per screen area |
| Free viewing vs task | which roles gain or lose attention when people have a goal (Wilcoxon per role, Holm) |
| Below the fold | how much attention goes to content that needs scrolling |
| Options and the choice | viewing time per option; whether the most viewed option was the chosen one (vs chance) |
| Said vs looked | questionnaire ratings vs viewing time on elements about each attribute (Spearman per person) |
| Model check | whether the second model gives the same ranking of roles |
| LLM vs human labels | agreement and Cohen's kappa (H1) |
| Figures | `fig_roles.png`, `fig_attention_index.png`, `fig_page_free.png`, `fig_page_goal.png` (where people looked, drawn on the page) |

Also written: `samples.csv` (every gaze sample with its element and labels),
`per_participant_roles.csv`, `per_participant_options.csv`.

### Adding another web page (e.g. a second app for the demonstration)

Make a folder `webapps/<name>/` with:

- **`index.html`**: the page. It must work as a plain file served by the app (no login, no live
  website). To use a real website's page: open it in Chrome, press `Ctrl+S`, choose *Webpage,
  Complete*, save into the folder and rename the main file to `index.html`. Remove cookie banners
  and pop-ups, and keep the content fixed (no carousels that change by themselves): the same element
  must be in the same place for every participant.
- **`config.json`**: copy `webapps/laptops/config.json` and change the title, the instructions, the
  questionnaire items and `choice_selector` (a CSS selector for the elements that end the task when
  clicked; the laptop page marks them with `data-choice="..."`, and the value is saved as the choice).

Then do steps 9 and 10 for it. A live website (any address outside this app) cannot be used: the
browser does not let one site read another site's layout.

### Sending the study to someone to check (e.g. your mentor)

```bash
python tools/make_share_package.py
```
writes `gaze-thesis-share_<date>.zip` next to the project folder: the code, `MENTOR.md`, the web
pages with their LLM labels, the results, and every session **without its face video** (the model
outputs are included, so the analysis can be re-run without face images or gaze models). Add
`--with-video <session folder>` only for sessions whose person agreed to share their video.

### Optional — see what the results look like before recording anyone

```bash
python tests/make_synthetic.py --out data_synthetic --participants 8
python pipelines/02_evaluate.py --data data_synthetic --results results_synthetic
python pipelines/03_report.py   --data data_synthetic --results results_synthetic
```
This makes 8 fake participants with known errors. The numbers say nothing about the real models;
it only shows the analysis working end to end.

---

## 5. How it works

### 5.1 The dots and the letter task (ground truth without clicks)

A dot appears; after 0.9 s a small letter appears inside it, readable only when looking straight
at it. The participant presses that letter. A correct key press proves they were looking at the
dot. For each dot, the frames from **0.5 s after it appeared** (the eyes have landed and settled)
to **0.1 s before the key press** are taken as "looking at the dot". A dot without a correct key
press within 4 s is marked invalid, excluded, and shown again once at the end.

### 5.2 Two kinds of error, both reported

| | Raw error | Calibrated error |
|---|---|---|
| Measures | the model as published | what the web app will actually get |
| Calibration | none | fitted on the 9 calibration dots |
| How | angle between the model's gaze direction and the true direction from the eye to the dot | angle at the eye between the estimated point and the dot (test dots only) |
| Models | L2CS-Net, UniGaze, ETH-XGaze; WebEyeTrack (its own screen point) | all six |

The **true direction** needs the 3-D position of the eyes and of the dot:
- the eyes: from the shared face pipeline (ptgaze), per frame. ptgaze guesses the camera's focal
  length, which scales all distances; the code rescales so the median eye distance equals the
  distance you measured;
- the dot: from the screen size and the camera position (centred above the screen,
  `camera above screen edge` cm higher, screen = flat plane).

Each angle model reports its two angles with its own sign rules. The right rule for each model
is picked on the **calibration dots only** (`geometry.fit_convention`), never on the test dots.

### 5.3 Calibration (`gazecore/calibration.py`)

- **Angle models (L2CS-Net, UniGaze, ETH-XGaze): angle correction.** Each model's two gaze angles
  get a small personal correction (an offset, plus scale/rotation when the data support it),
  fitted against the true angles from the eye to each calibration dot. The corrected gaze ray is
  then intersected with the screen at the eye position of that frame. Head movement after
  calibration is handled by the geometry, not learned, so the correction keeps working when the
  person moves.
- *Why not a regression on the screen point?* An earlier version fed the screen point and the raw
  angles together into a regression (still available: `02_evaluate.py --angle-calibration regression`).
  While the head is still during calibration both inputs agree, so the regression can split its
  weight between them arbitrarily; when the head moves later they disagree and the error jumps.
  In the pilot session where the participant moved, this made L2CS-Net 3.9° raw but 14.5°
  "calibrated". On synthetic data with a 6 cm head shift after calibration: regression 5.3–6.7°,
  angle correction 1.0–1.2°; with a still head: 0.5–1.0° vs 0.3–0.5°. Worth one paragraph in the
  thesis: it shows why calibration must respect geometry.
- **WebEyeTrack:** its screen point → degree-2 ridge.
- **EyeTrax / GazeTracking:** their features → ridge (degree 2 for GazeTracking's 6 numbers). These
  have no geometry, so they cannot separate head movement from gaze: expect them to suffer most
  when a participant moves after calibration.
- The ridge strength is chosen by **leave-one-dot-out** on the calibration dots. That error
  ("CV error") is also how the top models are chosen for fusion: the test dots are never used to
  choose anything.

### 5.4 Quality measures (`gazecore/metrics.py`), all in degrees of visual angle

| Measure | Meaning |
|---|---|
| Accuracy | average estimate for a dot vs the dot |
| Precision S2S | jitter: RMS angle between successive samples |
| Precision SD | spread of the samples around their own average |
| Face found | share of frames where the model produced an output |
| Drift | slope of the error over minutes since calibration (test + probe dots) |
| Bias | average offset; drift usually shows up as a growing bias |

### 5.5 Fusion (`gazecore/fusion.py`)

The top-k models (lowest calibration CV error over all participants) are combined, frame by frame:

| Method | What it does |
|---|---|
| Plain average | mean of the available models |
| Inverse-error weights | weights = 1 / CV error², from the participant's own calibration |
| **Fusion network** | a small neural network (2 layers, 64 and 32 units) that learns a correction on top of the inverse-error average, from: each model's estimate, how much the models disagree, eye position, head rotation, brightness |
| Oracle | for each dot, the model that happened to be best: an **upper bound**, not a usable method |

The fusion network is **always tested on a participant it was never trained on** (leave one
participant out): with 10 participants it trains 10 times, each time on 9 people. It needs at
least 3 participants. It is trained only on test and probe dots of the other participants,
because predictions on calibration dots are too optimistic (the mapping was fitted on them).

### 5.6 Statistics (`gazecore/stats.py`)

Each participant is averaged first, then the mean across participants gets a 95% bootstrap
interval. Models are compared with a **Friedman test** (participants as blocks) and **pairwise
Wilcoxon signed-rank tests** with Holm correction. **H5** (fusion beats the best single model) is a
one-sided Wilcoxon over participants, where "best single model" is the one with the lowest
calibration CV error, chosen before looking at the test dots. **H6** (more disagreement → more
error) is a Spearman correlation per participant, tested against zero. With fewer than 5
participants the tests fall back to dots as units, which overstates certainty; the report says so.

### 5.7 From gaze to page elements (Study 2)

- **Which elements:** `webtask.js` takes every visible element that is atomic (image, button,
  input, link, ...) or has its own text, and skips the text inside an atomic element (a button's
  label belongs to the button). An element's key is its position in the page's structure, so the
  same element has the same key for every participant and in the LLM labels.
- **Scrolling and layout changes:** every 100 ms the page checks the screen position of every
  visible element and logs a snapshot when anything changed. Each gaze sample is matched to the
  snapshot that was on screen at that moment. Fixed headers stay where they are; opened FAQ answers
  appear as new elements.
- **Calibration:** the same calibration as Study 1, fitted on that person's 25 dots (calibration +
  test dots; `--fit-dots calib` for 9 only).
- **Matching:** a running median over 3 samples removes single-frame spikes. A sample is **strict**
  when it is inside an element (the smallest one if they are nested), **snapped** when it is within
  1.5 cm of one (`--snap-cm`), otherwise **whitespace**. Samples within 0.15 s of a scroll step are
  left out (the content was moving).
- **Outcomes** per participant, then averaged over participants: share of viewing time, time to
  first look, visits (separate entries), never looked; **attention per area** = share of viewing
  time / share of the visible element area, so large elements do not win just by being large.

---

## 6. Assumptions and limits (write these in the thesis)

- Webcam centred above the screen; screen treated as a flat plane at the camera; page full screen.
- Distances use ptgaze's face model with an assumed focal length, corrected to the measured
  viewing distance; individual head positions are therefore approximate.
- The letter task proves the participant looked at the dot, not the exact fixation point within it
  (the dot is 22 px; roughly 0.5° at 60 cm).
- UniGaze runs on ptgaze's normalised face patch (same normalisation as UniGaze's own script:
  focal 960, distance 600 mm, 224 × 224); camera intrinsics differ slightly from UniGaze's demo.
- If used, GazeTracking takes MediaPipe's face box on frames where its own dlib detector finds no
  face (`GAZETRACKING_FACEBOX=mediapipe`); its eye landmarks, pupil detection and blink rule stay unchanged.
- WebEyeTrack needed four compatibility fixes for current libraries (listed at the top of
  `gazecore/models/webeyetrack.py`); its own per-user adaptation and smoothing filter are off so
  every model gets the same calibration.
- L2CS-Net uses its own face detector; the others share MediaPipe or dlib landmarks.
- Study 2: webcam gaze is accurate to about 2–4° (2–4 cm on a laptop screen), so single words or
  small icons cannot be told apart; results are reported per element and per role, and elements
  smaller than about 1.5 cm overlap with their neighbours (the snapped share in the report shows
  how often this matters).
- Study 2: element keys assume a static page (content is not inserted or reordered while it is
  viewed). The page must not be zoomed; the layout is logged in screen (CSS) pixels.

### What was tested before handing this over

| Part | Tested |
|---|---|
| All six models load together and produce output (Python 3.10, Linux, CPU) | ✅ on a sample face video |
| ETH-XGaze, WebEyeTrack, EyeTrax, GazeTracking with their real weights | ✅ |
| L2CS-Net and UniGaze with their real weights | ❌ the test machine could not download them; tested with placeholder weights of the same shape |
| Collector: full protocol in a real browser, wrong keys, missed dots | ✅ |
| Steps 1–3 on a real recording | ✅ |
| Setup steps 1–2 exactly as written, in a fresh Python 3.10 environment | ✅ (Linux) |
| WebEyeTrack on Python 3.11 after `tools/fix_webeyetrack.py` | ✅ (Linux) |
| GazeTracking face-box fallback, with dlib switched off | ✅ 19/20 frames on a sample video |
| Whole chain on two real pilot sessions on Windows (Python 3.11, CPU) | ✅ |
| Angle correction vs regression with head movement after calibration | ✅ synthetic data + unit test |
| Steps 2–3 on 8 synthetic participants (fusion network, statistics, figures) | ✅ |
| Web page task: recording, element logging, scrolling, blocked clicks in free viewing, choice, questionnaire (headless Chrome) | ✅ |
| Steps 9–12 end to end on recorded test sessions (sample face video, not real gaze) | ✅ |
| LLM labelling through Ollama's interface | ✅ with a stand-in server; ❌ not with a real model (the test machine cannot download one) |
| Windows / macOS, a GPU | ❌ not tested |

---

## 7. Troubleshooting

| Problem | Fix |
|---|---|
| `Cannot open camera` | Close other apps using the camera; try `--camera 1`; on macOS allow Terminal in Privacy & Security → Camera |
| `file or directory not found: #` or `unrecognized arguments: #` | A `#` comment was pasted with the command (zsh on macOS does not ignore it). Run the command without it |
| Page says "not full screen" | Press F11 (or allow full screen), click Start again |
| `l2cs: NOT loaded - weights missing` | Step 3 (the old Google Drive link gives 404; use the Hugging Face copy there) |
| `unigaze` or `ethxgaze` download error | Internet needed on first run; behind a proxy set `HF_ENDPOINT` or download once elsewhere |
| `No module named 'webeyetrack'` or missing model file | Step 2: install with `-e third_party/WebEyeTrack/python` |
| WebEyeTrack: `mutable default ... use default_factory` | You are on Python 3.11: `python tools/fix_webeyetrack.py` |
| WebEyeTrack: `Could not deserialize class 'Functional'` | TensorFlow too old: `pip install tensorflow==2.18.1` |
| Any error mentioning `numpy` versions | `pip install numpy==1.26.4 "ml-dtypes<0.6"` |
| dlib fails to install | `pip install dlib-bin` (prebuilt) |
| `pip check` warns that gaze-tracking wants numpy 2 / dlib and unigaze wants timm 0.3.2 | Expected and harmless: these are the pins skipped with `--no-deps`; `dlib-bin` provides dlib |
| `frame selection changed` in step 6 | You changed `--stride`; add `--force` |
| A model gives output on few frames in `check_models.py` (e.g. `7/20`) | `python tools/why_missing.py --model <name>` prints the reason per frame and saves the frames to `results/why_missing/` |
| One model fails, others fine | The rest of the pipeline continues without it; fix and re-run step 6 for that model only |
| Extraction too slow | Fast models first; `--stride 2`; or a GPU (`--device cuda`) |
| `04_label_page.py`: `cannot reach the model` | Ollama is not running or the model is not downloaded: start Ollama, run `ollama pull qwen2.5:7b` |
| `04_label_page.py`: `did not answer within ... s` | The model is too slow on this laptop for one batch: `--batch 10`, or `ollama pull qwen2.5:3b` and `--model qwen2.5:3b`. Run the same command again: it continues from the labels already saved |
| `04_label_page.py`: `inventory.json not found` | Step 9 first (recording app running, open /inventory) |
| `05_web_report.py`: `no web output for ...` | Step 11 for that model |
| A setting was typed wrongly in some sessions (camera offset, distance) | `python tools/set_meta.py cam_above_cm 1.1` (all sessions) or add `--sessions <folder>`; then steps 2, 3 and 5 again |
| Web page task: the dots do not react to keys after the page | Click once anywhere on the dot screen; report it, it should not happen |