"""Per-page results of a saved live session: heat map pictures, seconds per element, gaze points.

    python tools/live_results.py data_live/20261220_224742
    python tools/live_results.py data_live/20261220_224742 --shoot          # page pictures for sessions saved without them
    python tools/live_results.py data_live/20261220_224742 --tau 2 --sigma-cm 1.0
    python tools/live_results.py data_live/20261220_224742 --colours relative       # most-viewed spot darkest, on every page

Writes data_live/<session>/pages/ (see apps/live/results.py for the files). The live server does this
itself while it runs; use this tool for sessions saved before it did, or to draw the maps again with
other settings. The page pictures come from the snapshots the server saved (pages/*_page.jpg); with
--shoot, missing ones are taken now: each page of the demo app is opened in a browser at the width it had
in the session and photographed whole (needs Playwright and Chrome or Edge, as tools/snapshot_site.py).
The argument can also be a session.json file.
"""
from __future__ import annotations

import argparse
import asyncio
import functools
import http.server
import json
import sys
import threading
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from apps.live import results  # noqa: E402


def shoot(pages: dict, missing: list[str], channel: str) -> dict:
    """Full-page pictures of the given pages, served from the project folder."""
    from playwright.async_api import async_playwright

    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

    handler = functools.partial(Quiet, directory=str(ROOT))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"

    async def run():
        out = {}
        async with async_playwright() as p:
            kw = {} if channel == "bundled" else {"channel": channel}
            browser = await p.chromium.launch(**kw)
            for pid in missing:
                pg = pages[pid]
                tab = await browser.new_page(viewport={"width": pg["page_w"], "height": pg.get("vh", 864)})
                await tab.goto(base + pg.get("url", pid))
                await tab.wait_for_timeout(800)
                png = await tab.screenshot(full_page=True)
                out[pid] = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
                await tab.close()
            await browser.close()
        return out

    try:
        return asyncio.run(run())
    finally:
        srv.shutdown()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session", help="a data_live/<start time> folder or its session.json")
    ap.add_argument("--tau", type=float, default=1.0, help="darkening speed in seconds (dashboard default 1.0)")
    ap.add_argument("--opacity", type=float, default=0.8)
    ap.add_argument("--sigma-cm", type=float, default=None, help="spot size; default = the calibration accuracy")
    ap.add_argument("--snap-cm", type=float, default=1.5, help="element hit radius around a box, as in Study 2")
    ap.add_argument("--colours", default="auto", choices=["auto", "absolute", "relative"],
                    help="auto: relative colours (most-viewed spot darkest) for pages longer than 3 screens")
    ap.add_argument("--shoot", action="store_true", help="photograph pages that have no saved picture")
    ap.add_argument("--channel", default="chrome", choices=["chrome", "msedge", "bundled"])
    a = ap.parse_args()

    path = Path(a.session)
    file = path / "session.json" if path.is_dir() else path
    text = file.read_text(encoding="utf-8")
    state = json.loads(text[text.find("{"):])
    folder = file.parent
    backgrounds = {}
    if a.shoot:
        have = {p.name for p in (folder / "pages").glob("*_page.jpg")} if (folder / "pages").exists() else set()
        missing = [pid for i, (pid, pg) in enumerate(state["pages"].items(), 1)
                   if not pg.get("snapshot") and f"{results.page_file_stem(i, pg.get('name') or pid)}_page.jpg" not in have]
        if missing:
            print(f"[results] photographing {len(missing)} page(s) ...")
            backgrounds = shoot(state["pages"], missing, a.channel)
    out = results.export(state, folder, tau=a.tau, opacity=a.opacity, sigma_cm=a.sigma_cm, backgrounds=backgrounds,
                         snap_cm=a.snap_cm, colours=a.colours)
    print(f"[results] {len(state['pages'])} pages written to {out}")
    print((out / "summary.csv").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
