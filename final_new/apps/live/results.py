"""Per-page results of a live session: the heat map picture of each page and the gaze time per element.

Written into the session folder (data_live/<start time>/pages/) by the live server, and again by
tools/live_results.py for a saved session:

    pages/summary.csv                one row per page: name, url, seconds of gaze, samples, element looked at longest
    pages/<nn>_<page>.png            the whole page with its heat map, drawn as the dashboard draws it
    pages/<nn>_<page>_page.jpg       the page picture alone (the snapshot taken in the browser), for re-drawing later
    pages/<nn>_<page>_elements.csv   seconds of gaze on each element of the page, longest first
    pages/<nn>_<page>_points.csv     every usable gaze sample: page x, y (px) and its duration (s)
    pages/<nn>_<page>_part01.png ... a long page (more than 3 screens) also cut into parts of 2 screens, easier to view

Heat map (same rule as the dashboard): each sample adds its duration to a Gaussian spot whose standard
deviation is the accuracy measured on the check dots (0.6 to 3 cm; 1.5 cm before a calibration);
colour = 1 - exp(-seconds / tau) on a yellow-orange-red ramp, tau = 1 s, opacity 0.8. On a long page the
viewing time is spread so thin that these colours stay pale, so by default ("auto") a page longer than
3 screens uses relative colours instead: seconds / the page's largest value, the most-viewed spot darkest.
Element time, with the hit rule of Study 2 (pipelines/05_web_report.py): a sample inside one or more element
boxes goes to the smallest of them (nested elements are not counted twice); a sample outside every box goes
to the nearest element within 1.5 cm ("snapped", because webcam gaze is off by a few cm); the rest are
counted as "(no element)".
"""
from __future__ import annotations

import base64
import csv
import re
from pathlib import Path

import cv2
import numpy as np

CELL = 4                                   # heat grid cell in page pixels, as on the dashboard
STOPS = [(0.0, (255, 255, 204)), (0.25, (254, 217, 118)), (0.5, (253, 141, 60)), (0.75, (227, 26, 28)), (1.0, (128, 0, 38))]


def _ramp() -> np.ndarray:
    lut = np.zeros((256, 3))
    for i in range(256):
        t = i / 255
        for (t0, c0), (t1, c1) in zip(STOPS, STOPS[1:]):
            if t <= t1:
                f = (t - t0) / (t1 - t0)
                lut[i] = [c0[j] + f * (c1[j] - c0[j]) for j in range(3)]
                break
    return lut[:, ::-1]                    # RGB -> BGR for OpenCV


LUT_BGR = _ramp()


def sigma_cm_from(state: dict) -> float:
    acc = (state.get("calibration") or {}).get("acc_cm")
    return float(min(3.0, max(0.6, acc))) if acc else 1.5


def px_per_cm(state: dict) -> float:
    s = state.get("setup") or {}
    return s["w_px"] / s["w_cm"] if s.get("w_px") and s.get("w_cm") else 1536 / 34.5


def page_file_stem(order: int, name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "-", name).strip("-").lower() or "page"
    return f"{order:02d}_{slug[:40]}"


def heat_grid(points, w: int, h: int, sigma_px: float) -> np.ndarray:
    gw, gh = int(np.ceil(w / CELL)), int(np.ceil(h / CELL))
    d = np.zeros((gh, gw))
    s = max(sigma_px / CELL, 0.5)
    r = int(np.ceil(3 * s))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    k = np.exp(-(xx ** 2 + yy ** 2) / (2 * s * s))
    for x, y, sec in points:
        cx, cy = int(x // CELL), int(y // CELL)
        x0, x1, y0, y1 = max(0, cx - r), min(gw, cx + r + 1), max(0, cy - r), min(gh, cy + r + 1)
        if x0 < x1 and y0 < y1:
            d[y0:y1, x0:x1] += sec * k[y0 - cy + r:y1 - cy + r, x0 - cx + r:x1 - cx + r]
    return d


def decode_snapshot(data_url: str | None, w: int, h: int) -> np.ndarray | None:
    """The browser's page picture (a data URL, taken at a smaller scale) at full page size, or None."""
    if not data_url or "," not in data_url:
        return None
    img = cv2.imdecode(np.frombuffer(base64.b64decode(data_url.split(",", 1)[1]), np.uint8), cv2.IMREAD_COLOR)
    return None if img is None else cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


def wireframe(page: dict) -> np.ndarray:
    """Without a page picture: the element boxes in grey on white."""
    img = np.full((page["page_h"], page["page_w"], 3), 255, np.uint8)
    for e in page.get("elements", []):
        x, y, w, h = int(e["x"]), int(e["y"]), int(e["w"]), int(e["h"])
        cv2.rectangle(img, (x, y), (x + w, y + h), (205, 205, 205), 1)
    return img


def is_long(page: dict) -> bool:
    return page["page_h"] > 3 * (page.get("vh") or 864)


def render(page: dict, background: np.ndarray | None, sigma_px: float, tau: float = 1.0, opacity: float = 0.8,
           relative: bool = False) -> np.ndarray:
    w, h = page["page_w"], page["page_h"]
    base = background if background is not None else wireframe(page)
    d = heat_grid(page["points"], w, h, sigma_px)
    inten = d / d.max() if relative and d.max() > 0 else 1 - np.exp(-d / tau)
    color = LUT_BGR[np.clip(np.round(inten * 255), 0, 255).astype(int)]
    alpha = np.where(d > 0.002, opacity * np.minimum(1, 0.12 + 0.88 * inten), 0.0)
    color = cv2.resize(color, (d.shape[1] * CELL, d.shape[0] * CELL), interpolation=cv2.INTER_LINEAR)[:h, :w]
    alpha = cv2.resize(alpha, (d.shape[1] * CELL, d.shape[0] * CELL), interpolation=cv2.INTER_LINEAR)[:h, :w, None]
    return np.clip(base * (1 - alpha) + color * alpha, 0, 255).astype(np.uint8)


def hit(x: float, y: float, boxes: np.ndarray, snap_px: float) -> tuple[int, str]:
    """Index of the element hit at (x, y) and "strict" / "snapped" / "none" (Study 2's rule). boxes: (n, 4) l, t, w, h."""
    if not len(boxes):
        return -1, "none"
    l, t, w, h = boxes.T
    dist = np.hypot(np.maximum.reduce([l - x, np.zeros_like(l), x - (l + w)]),
                    np.maximum.reduce([t - y, np.zeros_like(t), y - (t + h)]))
    if (dist == 0).any():
        return int(np.argmin(np.where(dist == 0, w * h, np.inf))), "strict"
    j = int(np.argmin(dist))
    return (j, "snapped") if dist[j] <= snap_px else (-1, "none")


def element_times(page: dict, snap_px: float = 1.5 * 1536 / 34.5) -> list[dict]:
    """Seconds of gaze per element, longest first, with how much of it was inside the box (strict)."""
    els = page.get("elements", [])
    boxes = np.array([[e["x"], e["y"], e["w"], e["h"]] for e in els], float).reshape(-1, 4)
    secs, strict, counts = np.zeros(len(els) + 1), np.zeros(len(els) + 1), np.zeros(len(els) + 1, int)   # last: no element
    for x, y, sec in page["points"]:
        j, kind = hit(x, y, boxes, snap_px)
        secs[j] += sec
        counts[j] += 1
        if kind == "strict":
            strict[j] += sec
    total = secs.sum() or 1.0
    row = lambda i, e: {"tag": e.get("tag", ""), "text": e.get("text", ""), "x": e["x"], "y": e["y"], "w": e["w"], "h": e["h"],  # noqa: E731
                        "fixed": bool(e.get("fixed")), "seconds": round(float(secs[i]), 3), "seconds_inside": round(float(strict[i]), 3),
                        "samples": int(counts[i]), "share_pct": round(100 * float(secs[i]) / total, 1)}
    rows = [row(i, e) for i, e in enumerate(els) if counts[i]]
    if counts[-1]:
        rows.append({**row(-1, {"x": "", "y": "", "w": "", "h": "", "text": "(no element)"}), "fixed": ""})
    return sorted(rows, key=lambda r: -r["seconds"])


def _write_csv(path: Path, rows: list[dict], fields: list[str]):
    with path.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)


def export(state: dict, folder: Path, tau: float = 1.0, opacity: float = 0.8, sigma_cm: float | None = None,
           backgrounds: dict | None = None, snap_cm: float = 1.5, colours: str = "auto") -> Path:
    """Writes the per-page results of a session into folder/pages; returns that folder.
    backgrounds: page id -> picture (BGR, any size) to use instead of the page's own snapshot.
    colours: "absolute" (as the dashboard), "relative", or "auto" (relative for pages longer than 3 screens)."""
    out = Path(folder) / "pages"
    out.mkdir(parents=True, exist_ok=True)
    sigma_px = (sigma_cm or sigma_cm_from(state)) * px_per_cm(state)
    summary = []
    for order, (pid, page) in enumerate(state["pages"].items(), 1):
        stem = page_file_stem(order, page.get("name") or pid)
        w, h = page["page_w"], page["page_h"]
        bg = (backgrounds or {}).get(pid)
        if bg is not None:
            bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_AREA)
        else:
            bg = decode_snapshot(page.get("snapshot"), w, h)
        if bg is None and (out / f"{stem}_page.jpg").exists():           # saved by an earlier export
            img = cv2.imread(str(out / f"{stem}_page.jpg"))
            bg = None if img is None else cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        if bg is not None:
            cv2.imwrite(str(out / f"{stem}_page.jpg"), bg, [cv2.IMWRITE_JPEG_QUALITY, 88])
        relative = colours == "relative" or (colours == "auto" and is_long(page))
        img = render(page, bg, sigma_px, tau, opacity, relative)
        cv2.imwrite(str(out / f"{stem}.png"), img)
        for old in out.glob(f"{stem}_part*.png"):
            old.unlink()
        parts = 0
        if is_long(page):
            step = 2 * (page.get("vh") or 864)
            for parts, y0 in enumerate(range(0, h, step), 1):
                cv2.imwrite(str(out / f"{stem}_part{parts:02d}.png"), img[y0:y0 + step])
        els = element_times(page, snap_cm * px_per_cm(state))
        _write_csv(out / f"{stem}_elements.csv", els, ["tag", "text", "x", "y", "w", "h", "fixed", "seconds", "seconds_inside",
                                                        "samples", "share_pct"])
        _write_csv(out / f"{stem}_points.csv", [{"x": p[0], "y": p[1], "seconds": p[2]} for p in page["points"]], ["x", "y", "seconds"])
        top = next((e for e in els if e["text"] != "(no element)"), None)
        summary.append({"order": order, "page": page.get("name") or pid, "url": page.get("url", pid),
                        "seconds": round(sum(p[2] for p in page["points"]), 2), "samples": len(page["points"]),
                        "page_w": w, "page_h": h, "picture": "page picture" if bg is not None else "element boxes only",
                        "colours": "relative" if relative else "absolute", "parts": parts,
                        "longest_element": f"{top['tag']}: {top['text']}" if top else "", "longest_element_s": top["seconds"] if top else "",
                        "heat_map": f"{stem}.png"})
    _write_csv(out / "summary.csv", summary, ["order", "page", "url", "seconds", "samples", "page_w", "page_h", "picture", "colours", "parts",
                                              "longest_element", "longest_element_s", "heat_map"])
    return out
