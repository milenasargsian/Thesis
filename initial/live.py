"""Live combined gaze tracking + recording, with click-on-the-dot calibration and validation.

    python live.py --screen-cm 34.5x19.4 --dist-cm 60 --device cpu --l2cs-weights models/L2CSNet_gaze360.pkl

1. Calibration:  click the dots while looking at their centre (1/3/5/9 dots x rounds).
2. Validation:   more dots at random positions. Every model and the combined model are scored
                 on them, the table is printed and saved: this picks the best model for *you*.
3. Tracking:     stabilised combined gaze point (white ring, orange when you have moved a lot), single models as
                 coloured dots. Your mouse clicks keep the calibration alive (drift correction). Recorded to recordings/*.csv.
                 Keys: q/Esc stop, c toggle click-learning, r quick 3-dot re-check.

WebGazer is a browser model, so it is compared offline (collect.py + evaluate.py) and not part of this loop.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from Thesis.initial.gazelab.tracker import GazeTracker
from Thesis.initial.gazelab.models import FRAME_MODELS, MODEL_LABELS, Backbones, FrameContext, build_extractors

GRID = [0.08, 0.5, 0.92]
HIT_PX = 34
WIN = "gaze"
COLORS = [(66, 135, 245), (60, 180, 75), (245, 130, 48), (145, 30, 180), (70, 240, 240), (240, 50, 230)]  # BGR-ish


def screen_px_default() -> tuple[int, int]:
    try:
        import tkinter
        r = tkinter.Tk(); r.withdraw()
        wh = (r.winfo_screenwidth(), r.winfo_screenheight()); r.destroy()
        return wh
    except Exception:  # noqa: BLE001
        return 1920, 1080


class App:
    def __init__(self, a):
        self.a = a
        self.sw, self.sh = a.screen_px or screen_px_default()
        self.w_cm, self.h_cm = (float(x) for x in a.screen_cm.lower().split("x"))
        self.cap = cv2.VideoCapture(a.camera)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280); self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        if not self.cap.isOpened():
            raise SystemExit("Cannot open the camera")
        self.bbs = Backbones(a.device)
        self.ext = build_extractors(a.models, a.device, a.l2cs_weights)
        if len(self.ext) < 2:
            raise SystemExit("Need at least 2 models that load correctly to build a combined model.")
        self.models = list(self.ext)
        self.clicks: deque = deque()
        cv2.namedWindow(WIN, cv2.WND_PROP_FULLSCREEN)
        cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.setMouseCallback(WIN, lambda ev, x, y, *_: self.clicks.append((x, y, time.time())) if ev == cv2.EVENT_LBUTTONDOWN else None)

    # -- helpers
    def px2cm(self, x, y):
        return np.array([x / self.sw * self.w_cm, y / self.sh * self.h_cm])

    def cm2px(self, p):
        return int(p[0] / self.w_cm * self.sw), int(p[1] / self.h_cm * self.sh)

    def read(self):
        ok, f = self.cap.read()
        return f if ok else None

    def features(self, bgr):
        ctx = FrameContext(bgr, self.bbs)
        out = {}
        for m, e in self.ext.items():
            try:
                out[m] = e.extract(ctx)
            except Exception:  # noqa: BLE001
                out[m] = None
        return out

    def message(self, text):
        c = np.full((self.sh, self.sw, 3), 26, np.uint8)
        cv2.putText(c, text, (60, self.sh // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (230, 230, 230), 2, cv2.LINE_AA)
        cv2.imshow(WIN, c); cv2.waitKey(1)

    # -- click-on-dot collection
    def collect(self, plan, title):
        """plan: list of (u, v, grid_id). Returns list of dicts with JPEG frames recorded around each click."""
        recs, buf = [], deque()
        for i, (u, v, gid) in enumerate(plan):
            tx, ty = int(u * self.sw), int(v * self.sh)
            self.clicks.clear(); t_hit = None
            while True:
                f = self.read(); now = time.time()
                if f is not None:
                    buf.append((now, cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 92])[1]))
                while buf and buf[0][0] < now - 1.0:
                    buf.popleft()
                canvas = np.full((self.sh, self.sw, 3), 26, np.uint8)
                cv2.circle(canvas, (tx, ty), 22, (60, 60, 230) if t_hit is None else (80, 200, 80), 3)
                cv2.circle(canvas, (tx, ty), 3, (255, 255, 255), -1)
                cv2.putText(canvas, f"{title} {i + 1}/{len(plan)}: look at the centre of the dot, then click it", (30, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, .7, (170, 170, 170), 1, cv2.LINE_AA)
                cv2.imshow(WIN, canvas)
                if cv2.waitKey(1) in (27, ord("q")):
                    raise KeyboardInterrupt
                while self.clicks and t_hit is None:
                    cx, cy, ct = self.clicks.popleft()
                    if np.hypot(cx - tx, cy - ty) <= HIT_PX:
                        t_hit = ct
                if t_hit is not None and now >= t_hit + 0.15:
                    frames = [j for t, j in buf if t_hit - 0.6 <= t <= t_hit + 0.15]
                    recs.append({"grid_id": gid, "target_cm": self.px2cm(tx, ty), "jpgs": frames})
                    time.sleep(0.25)
                    break
        return recs

    def featurize(self, recs):
        feats = {m: [] for m in self.models}; grid, tgt, cid, cx = [], [], [], []
        for ci, r in enumerate(recs):
            for j in r["jpgs"]:
                img = cv2.imdecode(j, cv2.IMREAD_COLOR)
                fc = FrameContext(img, self.bbs)
                cx.append(fc.context_vector())
                for m in self.models:
                    feats[m].append(self._safe(self.ext[m], fc))
                grid.append(r["grid_id"]); tgt.append(r["target_cm"]); cid.append(ci)
        out = {}
        for m in self.models:
            d = max((len(v) for v in feats[m] if v is not None), default=2)
            arr = np.full((len(grid), d), np.nan)
            for i, v in enumerate(feats[m]):
                if v is not None:
                    arr[i, :len(v)] = v
            out[m] = arr
        return out, np.array(cx), np.array(grid), np.array(tgt), np.array(cid)

    # -- phases
    def run(self):
        a = self.a
        rng = np.random.default_rng(a.seed)
        n_cal = {1: [4], 3: [0, 2, 7], 5: [0, 2, 4, 6, 8], 9: list(range(9))}[a.calib_dots]
        cal_plan = []
        for _ in range(a.rounds):
            for g in rng.permutation(n_cal):
                cal_plan.append((GRID[int(g) % 3], GRID[int(g) // 3], int(g)))
        self.message(f"Calibration: {len(cal_plan)} dots. Look at each dot, then click it. Press any key to start."); cv2.waitKey(0)
        cal = self.collect(cal_plan, "Calibration")
        self.message("Processing calibration frames with all models... please wait")
        F, ctx, grid, tgt, _ = self.featurize(cal)
        self.tracker = GazeTracker(self.models, kind="geometric", combine=a.combine, adapt=a.adapt, stabilize=not a.no_stabilize,
                                   screen_cm=(self.w_cm, self.h_cm)).calibrate(F, ctx, grid, tgt)
        print("[live] calibrated:", self.tracker.cg.describe())

        if a.validate:
            val_plan, prev = [], np.array([.5, .5])
            while len(val_plan) < a.validate:
                p = np.array([rng.uniform(.06, .94), rng.uniform(.08, .92)])
                if np.hypot((p[0] - prev[0]) * 1.7, p[1] - prev[1]) >= .35:
                    val_plan.append((p[0], p[1], -1)); prev = p
            self.message("Validation: more dots, same thing. Press any key."); cv2.waitKey(0)
            val = self.collect(val_plan, "Validation")
            self.message("Scoring models... please wait")
            Fv, Cv, _, tv, cid = self.featurize(val)
            cg = self.tracker.cg
            P = cg.predict_models(Fv, Cv); comb = cg.combine(P)
            rows = {}
            for name, pred in [*[(m, P[i]) for i, m in enumerate(self.models)], ("combined", comb)]:
                errs = []
                for c in np.unique(cid):
                    p = pred[cid == c]; p = p[np.isfinite(p).all(1)]
                    if len(p):
                        errs.append(np.linalg.norm(np.median(p, 0) - tv[cid == c][0]))
                rows[name] = {"mean_cm": float(np.mean(errs)) if errs else None, "clicks_scored": len(errs),
                              "mean_deg": float(np.degrees(np.arctan2(np.mean(errs), a.dist_cm))) if errs else None}
            ranked = sorted(rows.items(), key=lambda kv: (kv[1]["mean_cm"] is None, kv[1]["mean_cm"] or 0))
            print("\n[live] validation (mean click error):")
            for n, r in ranked:
                print(f"  {MODEL_LABELS.get(n, n):32s} {r['mean_cm'] if r['mean_cm'] is None else round(r['mean_cm'], 2)} cm"
                      f"  ({r['clicks_scored']} clicks)")
            print(f"[live] best for this session: {ranked[0][0]}\n")
            Path(a.out).mkdir(exist_ok=True)
            (Path(a.out) / f"validation_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(
                json.dumps({"weights": dict(zip(self.models, map(float, cg.weights))), "results": rows}, indent=1))
        self.track()

    def track(self):
        """Live loop. Mouse clicks are implicit calibration (you look where you click): this is what keeps the mapping
        from drifting. The ring turns orange when the posture monitor says you have moved a lot (a quick re-check
        with 'r' - 3 dots - is then advisable)."""
        tr = self.tracker
        Path(self.a.out).mkdir(exist_ok=True)
        path = Path(self.a.out) / f"gaze_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        fh = path.open("w")
        fh.write("t,fps,x_px,y_px,raw_x_px,raw_y_px,bias_x_cm,bias_y_cm,posture," + ",".join(f"{m}_x_px,{m}_y_px" for m in self.models) + "\n")
        t0, last, fps, learn, used = time.time(), time.time(), 0.0, True, 0
        print(f"[live] tracking -> {path}   keys: q/Esc stop, c toggle click-learning, r 3-dot re-check")
        self.clicks.clear()
        while True:
            f = self.read()
            if f is None:
                continue
            ctx = FrameContext(f, self.bbs)
            now = time.time(); t = now - t0
            res = tr.process({m: self._safe(e, ctx) for m, e in self.ext.items()}, ctx.context_vector(), t)
            fps = 0.9 * fps + 0.1 / max(now - last, 1e-3); last = now
            while self.clicks:
                cx, cy, _ = self.clicks.popleft()
                if learn and tr.feedback(self.px2cm(cx, cy), t):
                    used += 1
            canvas = np.full((self.sh, self.sw, 3), 26, np.uint8)
            cells = []
            for i, m in enumerate(self.models):
                p = res.per_model.get(m)
                cells += list(self.cm2px(p)) if p is not None else ["", ""]
                if p is not None:
                    cv2.circle(canvas, self.cm2px(p), 8, COLORS[i % 6], -1)
                cv2.putText(canvas, MODEL_LABELS.get(m, m), (30, 100 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, .55, COLORS[i % 6], 1, cv2.LINE_AA)
            warn = bool(res.posture.get("moved"))
            if res.out is not None:
                col = (40, 160, 255) if warn else (255, 255, 255)
                cv2.circle(canvas, self.cm2px(res.out), 26, col, 3); cv2.circle(canvas, self.cm2px(res.out), 4, col, -1)
            cv2.putText(canvas, f"combined ({self.a.combine}, adapt={self.a.adapt})  FPS {fps:.1f}  click-learning {'ON' if learn else 'off'} ({used} clicks used)"
                        f"   bias ({res.bias[0]:+.1f},{res.bias[1]:+.1f}) cm", (30, 36), cv2.FONT_HERSHEY_SIMPLEX, .65, (230, 230, 230), 2, cv2.LINE_AA)
            if warn:
                cv2.putText(canvas, "You moved a lot since calibration - press r for a quick 3-dot re-check", (30, 68), cv2.FONT_HERSHEY_SIMPLEX, .65, (40, 160, 255), 2, cv2.LINE_AA)
            cv2.imshow(WIN, canvas)
            o, r_ = (self.cm2px(res.out) if res.out is not None else ("", "")), (self.cm2px(res.raw) if res.raw is not None else ("", ""))
            fh.write(f"{t:.3f},{fps:.1f},{o[0]},{o[1]},{r_[0]},{r_[1]},{res.bias[0]:.2f},{res.bias[1]:.2f},{int(warn)}," + ",".join(map(str, cells)) + "\n")
            k = cv2.waitKey(1)
            if k in (27, ord("q")):
                break
            if k == ord("c"):
                learn = not learn
            if k == ord("r"):
                self.recheck()
                self.clicks.clear()
        fh.close()
        print(f"[live] saved {path}")

    def recheck(self):
        """Quick re-calibration: 3 dots, replaces the calibration (posture reference is reset too)."""
        plan = [(GRID[g % 3], GRID[g // 3], g) for g in (0, 2, 7)]
        recs = self.collect(plan, "Re-check")
        F, ctx, grid, tgt, _ = self.featurize(recs)
        self.tracker.calibrate(F, ctx, grid, tgt)

    @staticmethod
    def _safe(e, ctx):
        try:
            return e.extract(ctx)
        except Exception:  # noqa: BLE001
            return None

    def close(self):
        self.cap.release(); cv2.destroyAllWindows()
        for e in self.ext.values():
            e.close()
        self.bbs.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=FRAME_MODELS, choices=FRAME_MODELS)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--l2cs-weights", default="models/L2CSNet_gaze360.pkl")
    ap.add_argument("--screen-cm", default="34.5x19.4", help="visible screen size WxH in cm (measure it!)")
    ap.add_argument("--dist-cm", type=float, default=60)
    ap.add_argument("--screen-px", type=lambda s: tuple(int(x) for x in s.lower().split("x")), default=None, help="e.g. 1920x1080 (auto-detected)")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--calib-dots", type=int, default=5, choices=[1, 3, 5, 9], help="calibration dots (fewer = quicker; the geometric calibrator copes with 3-5)")
    ap.add_argument("--rounds", type=int, default=2, help="how often each calibration dot is shown")
    ap.add_argument("--validate", type=int, default=12, help="validation dots (0 = skip)")
    ap.add_argument("--combine", default="robust", choices=["robust", "weighted", "mean"])
    ap.add_argument("--adapt", default="bias", choices=["none", "bias", "affine"], help="online drift correction from your clicks")
    ap.add_argument("--no-stabilize", action="store_true")
    ap.add_argument("--out", default="recordings")
    ap.add_argument("--seed", type=int, default=0)
    app = App(ap.parse_args())
    try:
        app.run()
    except KeyboardInterrupt:
        print("[live] stopped")
    finally:
        app.close()


if __name__ == "__main__":
    main()
