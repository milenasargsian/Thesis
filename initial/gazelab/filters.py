"""Temporal processing of the gaze point: jitter reduction without lag, outlier/blink handling, fixations.

All positions are screen coordinates in cm, times in seconds.
"""
from __future__ import annotations

from collections import deque

import numpy as np


class OneEuro:
    """One-Euro filter (Casiez et al. 2012) for a 2-D point: strong smoothing when the gaze is still, almost no
    lag when it moves fast. cutoff = min_cutoff + beta * speed."""

    def __init__(self, min_cutoff: float = 0.8, beta: float = 0.5, d_cutoff: float = 1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self) -> None:
        self.x = self.dx = self.t = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, p, t: float) -> np.ndarray:
        p = np.asarray(p, float)
        if self.t is None:
            self.x, self.dx, self.t = p.copy(), np.zeros_like(p), t
            return p
        dt = max(t - self.t, 1e-3)
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = a_d * (p - self.x) / dt + (1 - a_d) * self.dx
        a = self._alpha(self.min_cutoff + self.beta * float(np.linalg.norm(self.dx)), dt)
        self.x = a * p + (1 - a) * self.x
        self.t = t
        return self.x.copy()


class GazeStabilizer:
    """Per-frame post-processing of the (combined) gaze point.

    1. Missing frame (blink, face lost): hold the last output for `hold_s`, then report None.
    2. Spike gate: a jump larger than `spike_cm` that also lands outside `bounds` (the screen plus a margin) is
       believed only if the next frame confirms the new location - a single-frame outlier from a bad landmark or a
       blink is ignored. Jumps that land on the screen are real saccades and pass immediately (delaying them costs
       one frame of error at every saccade); per-model outliers are already removed by the robust ensemble.
    3. One-Euro filter.
    4. Fixation snapping: while the filtered gaze stays within `fix_disp_cm` for `fix_min_s`, output the median of
       the fixation so far, which removes the remaining jitter on a fixation.
    """

    def __init__(self, min_cutoff: float = 0.8, beta: float = 0.5, spike_cm: float = 15.0, hold_s: float = 0.4,
                 fix_disp_cm: float = 3.0, fix_min_s: float = 0.15, fix_window_s: float = 0.8, snap: bool = True,
                 bounds: tuple | None = None):
        self.filt = OneEuro(min_cutoff, beta)
        self.spike_cm, self.hold_s, self.snap, self.bounds = spike_cm, hold_s, snap, bounds   # bounds = (x0, y0, x1, y1)
        self.fix_disp_cm, self.fix_min_s, self.fix_window_s = fix_disp_cm, fix_min_s, fix_window_s
        self.reset()

    def reset(self) -> None:
        self.filt.reset()
        self.last_in = self.last_out = self.pending = None
        self.last_t_valid = -1e9
        self.win: deque = deque()

    def _implausible(self, p) -> bool:
        if self.bounds is None:
            return True
        x0, y0, x1, y1 = self.bounds
        return not (x0 <= p[0] <= x1 and y0 <= p[1] <= y1)

    def update(self, p, t: float):
        if p is None or not np.isfinite(np.asarray(p, float)).all():
            if self.last_out is not None and t - self.last_t_valid <= self.hold_s:
                return self.last_out.copy()
            return None
        p = np.asarray(p, float)
        if self.last_in is not None and np.linalg.norm(p - self.last_in) > self.spike_cm and self._implausible(p):
            if self.pending is not None and np.linalg.norm(p - self.pending) < self.spike_cm / 3:
                self.filt.reset()                                  # confirmed jump: a real saccade
                self.win.clear()
            else:
                self.pending = p                                   # unconfirmed: treat as missing for now
                return None if self.last_out is None else self.last_out.copy()
        self.pending = None
        self.last_in, self.last_t_valid = p, t
        f = self.filt(p, t)
        out = f
        if self.snap:
            if self.win and np.linalg.norm(f - np.median([w[1] for w in self.win], axis=0)) > 2 * self.fix_disp_cm:
                self.win.clear()                                   # gaze left the fixation: start a new window
            self.win.append((t, f))
            while self.win and t - self.win[0][0] > self.fix_window_s:
                self.win.popleft()
            pts = np.array([w[1] for w in self.win])
            if len(pts) >= 3 and t - self.win[0][0] >= self.fix_min_s:
                med = np.median(pts, axis=0)
                if np.all(np.linalg.norm(pts - med, axis=1) <= self.fix_disp_cm):
                    out = med
        self.last_out = np.asarray(out, float)
        return self.last_out.copy()


def detect_fixations(points: np.ndarray, times: np.ndarray, max_disp_cm: float = 2.0, min_dur_s: float = 0.1):
    """I-DT fixation detection. Returns a list of (start_index, end_index_inclusive, centroid(2,), duration_s)."""
    pts, ts = np.asarray(points, float), np.asarray(times, float)
    out, i, n = [], 0, len(pts)
    while i < n:
        j = i
        while j < n and ts[j] - ts[i] < min_dur_s:
            j += 1
        if j >= n:
            break
        def disp(a, b):
            w = pts[a:b + 1]
            return (w[:, 0].max() - w[:, 0].min()) + (w[:, 1].max() - w[:, 1].min())
        if disp(i, j) <= max_disp_cm:
            while j + 1 < n and disp(i, j + 1) <= max_disp_cm:
                j += 1
            out.append((i, j, np.median(pts[i:j + 1], axis=0), float(ts[j] - ts[i])))
            i = j + 1
        else:
            i += 1
    return out
