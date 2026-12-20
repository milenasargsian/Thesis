"""Save a real website as a local, frozen copy that the live demo (and the study) can show.

    python tools/snapshot_site.py https://www.example.com --name example
    python tools/snapshot_site.py https://shop.example.com/laptops --name shop --max-pages 6 --depth 1
    python tools/snapshot_site.py https://site.example --name site --remove "#newsletter-popup" --remove ".chat-widget"
    python tools/snapshot_site.py https://site.example --name site --manual     # you browse; Enter saves each page

Writes webapps/<name>/: index.html (the start page), one .html file per further page, assets/ (CSS,
images, fonts) and config.json. Then choose it on the start screen of apps/live (python apps/live/server.py).

Why not curl or wget: they fetch the HTML the server sends. Many sites build their content with
JavaScript after loading, fetch images lazily while scrolling, or add styles through script, so the
raw HTML shows a different (often empty) page. This tool opens each page in a real browser (your
installed Chrome or Edge, through Playwright), waits until it has loaded, scrolls through it so lazy
images load, and then saves the page as rendered:

  - the final DOM, with scripts, frames and inline event handlers removed: the copy is static, so the
    same element is in the same place for every viewer (needed for gaze analysis) and nothing in it
    calls back to the real site
  - every stylesheet, image and font it used, stored locally; url(...) references inside CSS rewritten
  - styles that scripts added through the CSSOM (CSS-in-JS) written out as normal <style> text
  - links between the saved pages rewritten to the local files; other links keep their real address
    (the live demo blocks them)
  - fixed cookie and consent banners removed (plus any elements given with --remove)

The pages are rendered at the screen size of the study laptop (1536 x 864 CSS pixels) by default,
so responsive sites choose the same layout as on that screen.

Sites with bot protection (Cloudflare, "Client Challenge", "Just a moment...") refuse the invisible
browser. Then use --headed (a visible Chrome window does the same automatic capture) or --manual:
a Chrome window opens, you accept the cookie banner, browse to the pages you want and press Enter
in the terminal on each one; links between the pages you saved are made local.

Be considerate: the tool reads robots.txt and skips pages it disallows (unless --ignore-robots),
waits between pages, and stops after --max-pages. Use the copy for research and demonstrations,
keep it local, do not capture pages behind a login or with personal data, and check the site's
terms of use. JavaScript features (drop-down menus, carousels, filters) do not work in the frozen
copy; native HTML features such as <details> do.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import re
import sys
import time
from datetime import date
from pathlib import Path
from urllib.parse import urldefrag, urljoin, urlparse
from urllib.robotparser import RobotFileParser

ROOT = Path(__file__).resolve().parents[1]
ASSET_TYPES = {"stylesheet", "image", "font", "media"}
MAX_ASSET_BYTES = 15_000_000
SKIP_LINK = re.compile(r"\.(pdf|zip|rar|7z|exe|dmg|mp4|mp3|webm|avi|mov|jpg|jpeg|png|gif|svg|webp|ico|xml|json|css|js)$", re.I)
DEFAULT_EXCLUDE = r"(log-?in|log-?out|sign-?in|sign-?up|register|account|cart|basket|checkout|password|wp-admin)"

# ---------------------------------------------------------------- code that runs inside the page
SETTLE_JS = """async (removeSelectors) => {
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  // scroll through the page so lazily loaded images and sections load, then back to the top
  let last = -1;
  for (let i = 0; i < 60 && window.scrollY !== last; i++) {
    last = window.scrollY; window.scrollBy(0, Math.round(innerHeight * 0.8)); await sleep(250);
  }
  await sleep(800); window.scrollTo(0, 0); await sleep(400);
  // remove consent banners and chat widgets that sit on top of the page
  const banner = /(cookie|consent|gdpr|onetrust|cmp-|truste|didomi|usercentrics|chat-widget|intercom)/i;
  for (const el of document.querySelectorAll("body *")) {
    const pos = getComputedStyle(el).position;
    const tag = (el.id || "") + " " + (el.className && el.className.baseVal === undefined ? el.className : "") + " " + (el.getAttribute("aria-label") || "");
    if ((pos === "fixed" || pos === "sticky") && banner.test(tag)) el.remove();
  }
  for (const sel of removeSelectors) document.querySelectorAll(sel).forEach(n => n.remove());
  document.documentElement.style.overflow = ""; document.body.style.overflow = "";     // modals often lock scrolling
  return document.title;
}"""

SERIALIZE_JS = """() => {
  const abs = u => { try { return new URL(u, document.baseURI).href; } catch (e) { return null; } };
  const A = u => { const a = u && abs(u.trim()); return a && /^https?:/.test(a) ? `__ASSET__(${a})` : u; };
  const P = u => { const a = u && abs(u.trim()); return a && /^https?:/.test(a) ? `__PAGE__(${a})` : u; };
  const cssUrls = (css, base) => css.replace(/url\\(\\s*(['"]?)([^'")]+)\\1\\s*\\)/g, (m, q, u) => {
    if (/^(data:|#)/.test(u)) return m;
    try { return `url("__ASSET__(${new URL(u, base).href})")`; } catch (e) { return m; }
  });
  // freeze images on the source the browser actually chose
  for (const img of document.querySelectorAll("img")) {
    const s = img.currentSrc || img.src;
    if (s) img.setAttribute("src", s);
    for (const k of ["srcset", "sizes", "loading", "data-src", "data-srcset", "data-lazy", "data-lazy-src"]) img.removeAttribute(k);
  }
  // CSS that scripts inserted through the CSSOM is not in the <style> text: write it out
  const styleText = [...document.querySelectorAll("style")].map(st => {
    try { const r = st.sheet ? [...st.sheet.cssRules].map(x => x.cssText).join("\\n") : ""; return r.length > st.textContent.trim().length ? r : st.textContent; }
    catch (e) { return st.textContent; }
  });
  let adopted = "";
  for (const sh of (document.adoptedStyleSheets || [])) { try { adopted += [...sh.cssRules].map(r => r.cssText).join("\\n"); } catch (e) {} }

  const clone = document.documentElement.cloneNode(true);
  clone.querySelectorAll("style").forEach((st, i) => { st.textContent = cssUrls(styleText[i] ?? st.textContent, document.baseURI); });
  clone.querySelectorAll("picture source, script, noscript, iframe, object, embed, base, template, " +
    "link[rel~=preload], link[rel~=modulepreload], link[rel~=prefetch], link[rel~=dns-prefetch], link[rel~=preconnect], link[rel~=manifest], meta[http-equiv]")
    .forEach(n => n.remove());
  for (const el of clone.querySelectorAll("*")) {
    for (const at of [...el.attributes]) if (/^on/i.test(at.name)) el.removeAttribute(at.name);
  }
  clone.querySelectorAll("img[src], video[src], audio[src], source[src], input[type=image][src]").forEach(el => el.setAttribute("src", A(el.getAttribute("src"))));
  clone.querySelectorAll("[poster]").forEach(el => el.setAttribute("poster", A(el.getAttribute("poster"))));
  clone.querySelectorAll("link[href]").forEach(el => el.setAttribute("href", A(el.getAttribute("href"))));
  clone.querySelectorAll("image[href], image[*|href]").forEach(el => { const h = el.getAttribute("href"); if (h) el.setAttribute("href", A(h)); });
  clone.querySelectorAll("a[href], area[href]").forEach(el => {
    const h = el.getAttribute("href").trim();
    if (/^javascript:/i.test(h)) el.setAttribute("href", "#");
    else if (!h.startsWith("#") && !/^(mailto|tel|sms):/i.test(h)) el.setAttribute("href", P(h));
  });
  clone.querySelectorAll("[style]").forEach(el => el.setAttribute("style", cssUrls(el.getAttribute("style"), document.baseURI)));
  clone.querySelectorAll("form").forEach(f => f.removeAttribute("action"));
  if (adopted) { const st = document.createElement("style"); st.textContent = cssUrls(adopted, document.baseURI); clone.querySelector("head").appendChild(st); }
  const meta = document.createElement("meta"); meta.setAttribute("name", "snapshot-source"); meta.setAttribute("content", location.href);
  clone.querySelector("head").prepend(meta);
  return "<!doctype html>\\n" + clone.outerHTML;
}"""

LINKS_JS = """() => [...document.querySelectorAll("a[href]")].map(a => a.href).filter(h => /^https?:/.test(h))"""


# ---------------------------------------------------------------- helpers
def norm(url: str) -> str:
    """URL without fragment and with a trailing slash on bare hosts, used as the identity of a page."""
    u = urldefrag(url)[0]
    p = urlparse(u)
    return u if p.path else u + "/"


def slug(url: str, used: set[str]) -> str:
    p = urlparse(url)
    s = re.sub(r"[^A-Za-z0-9]+", "-", (p.path.strip("/") + ("-" + p.query if p.query else "")).lower()).strip("-")[:60] or "page"
    s = re.sub(r"-(html?|php|aspx?)$", "", s)
    name, k = f"{s}.html", 2
    while name in used:
        name, k = f"{s}-{k}.html", k + 1
    used.add(name)
    return name


def asset_name(url: str, content_type: str | None) -> str:
    ext = Path(urlparse(url).path).suffix.lower()
    if not re.fullmatch(r"\.[a-z0-9]{1,5}", ext or ""):
        ext = mimetypes.guess_extension((content_type or "").split(";")[0].strip()) or ".bin"
    return hashlib.sha1(url.encode()).hexdigest()[:16] + ext


CHALLENGE = re.compile(r"(just a moment|client challenge|attention required|verify you are human|captcha|access denied|are you a robot)", re.I)


def launch(p, channel: str, path: str | None = None, headed: bool = False):
    if path:
        return p.chromium.launch(executable_path=path, headless=not headed)
    for ch in ([channel] if channel != "bundled" else []) + ["msedge" if channel == "chrome" else "chrome"]:
        try:
            return p.chromium.launch(channel=ch, headless=not headed)
        except Exception:  # noqa: BLE001 - try the next browser
            continue
    try:
        return p.chromium.launch(headless=not headed)
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"No browser found ({e}). Install Chrome or Edge, or run: python -m playwright install chromium")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("url", help="the start page")
    ap.add_argument("--name", required=True, help="folder name under webapps/ (letters, digits, - and _)")
    ap.add_argument("--max-pages", type=int, default=8, help="stop after this many pages (default 8)")
    ap.add_argument("--depth", type=int, default=1, help="link levels to follow from the start page (default 1; 0 = start page only)")
    ap.add_argument("--same-prefix", action="store_true", help="only follow links whose path starts with the start page's folder")
    ap.add_argument("--exclude", default=DEFAULT_EXCLUDE, help="regular expression: links whose URL matches are not followed")
    ap.add_argument("--remove", action="append", default=[], metavar="CSS", help="CSS selector of elements to delete before saving (repeatable)")
    ap.add_argument("--width", type=int, default=1536)
    ap.add_argument("--height", type=int, default=864)
    ap.add_argument("--wait", type=float, default=1.5, help="extra seconds to wait after each page has loaded")
    ap.add_argument("--delay", type=float, default=1.0, help="seconds between pages (be gentle with the site)")
    ap.add_argument("--channel", default="chrome", choices=["chrome", "msedge", "bundled"], help="which installed browser Playwright drives")
    ap.add_argument("--browser-path", help="path to a Chrome/Chromium executable, if Playwright cannot find one")
    ap.add_argument("--headed", action="store_true", help="show the browser window (helps with bot protection)")
    ap.add_argument("--manual", action="store_true", help="you browse in a visible window and press Enter to save each page")
    ap.add_argument("--ignore-robots", action="store_true")
    ap.add_argument("--force", action="store_true", help="overwrite webapps/<name> if it exists")
    a = ap.parse_args()

    if not re.fullmatch(r"[A-Za-z0-9_-]+", a.name):
        raise SystemExit("--name: use letters, digits, - and _ only")
    out = ROOT / "webapps" / a.name
    if out.exists() and any(out.iterdir()) and not a.force:
        raise SystemExit(f"{out} already exists; choose another --name or add --force")
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        raise SystemExit("Needs Playwright: pip install playwright   (it drives your installed Chrome or Edge)")

    start = norm(a.url)
    host = urlparse(start).netloc
    prefix = urlparse(start).path.rsplit("/", 1)[0] + "/"
    exclude = re.compile(a.exclude, re.I) if a.exclude else None
    out.mkdir(parents=True, exist_ok=True)
    (out / "assets").mkdir(exist_ok=True)

    store: dict[str, tuple[str, bytes]] = {}          # asset URL -> (content type, body)
    pages: list[dict] = []                            # {url, title, html, depth}

    with sync_playwright() as p:
        browser = launch(p, a.channel, a.browser_path, headed=a.headed or a.manual)
        ctx = browser.new_context(viewport={"width": a.width, "height": a.height}, device_scale_factor=1, locale="en-US")

        def on_response(resp):
            try:
                if resp.request.resource_type in ASSET_TYPES and resp.ok and resp.url not in store:
                    body = resp.body()
                    if len(body) <= MAX_ASSET_BYTES:
                        store[resp.url] = (resp.headers.get("content-type", ""), body)
            except Exception:  # noqa: BLE001 - redirects and aborted requests have no body
                pass
        ctx.on("response", on_response)

        robots = RobotFileParser()
        if not a.ignore_robots:
            try:
                r = ctx.request.get(f"{urlparse(start).scheme}://{host}/robots.txt", timeout=15000)
                robots.parse(r.text().splitlines() if r.ok else [])
            except Exception:  # noqa: BLE001
                robots.parse([])
        allowed = (lambda u: True) if a.ignore_robots else (lambda u: robots.can_fetch("*", u))

        def capture(page, asked: str, depth: int) -> bool:
            try:
                page.wait_for_load_state("networkidle", timeout=8000)
            except Exception:  # noqa: BLE001 - sites that never go quiet (analytics, live chat)
                pass
            time.sleep(a.wait)
            title = page.evaluate(SETTLE_JS, a.remove)
            if CHALLENGE.search(title or ""):
                print(f"[snapshot] WARNING: \"{title}\" looks like a bot-protection page, not the site. "
                      f"Try --headed, or --manual and pass the check in the window.")
                if not a.manual:
                    return False
            html = page.evaluate(SERIALIZE_JS)
            final = norm(page.url)
            if any(pg["url"] == final for pg in pages):
                print(f"[snapshot] already saved: {final}")
                return False
            pages.append({"url": final, "asked": asked, "title": title, "html": html, "depth": depth})
            print(f"[snapshot] page {len(pages)}: {final}  ({(title or '')[:60]})")
            return True

        queue, seen = [(start, 0)], {start}
        if a.manual:
            page = ctx.new_page()
            page.goto(start, wait_until="load", timeout=60000)
            print("[snapshot] A browser window is open. Accept or close any cookie banner, go to a page you want,\n"
                  "           then press Enter here to save it. Type q and Enter when you are done.")
            while len(pages) < a.max_pages:
                if input(f"[snapshot] Enter = save the page shown ({len(pages)} saved), q = finish: ").strip().lower() == "q":
                    break
                try:
                    capture(page, norm(page.url), 0)
                except Exception as e:  # noqa: BLE001
                    print(f"[snapshot] could not save this page ({type(e).__name__}: {str(e)[:120]})")
            queue = []
        while queue and len(pages) < a.max_pages:
            url, depth = queue.pop(0)
            if not allowed(url):
                print(f"[snapshot] skipped (robots.txt): {url}")
                continue
            page = ctx.new_page()
            try:
                resp = page.goto(url, wait_until="load", timeout=45000)
                if resp is not None and not resp.ok:
                    print(f"[snapshot] skipped (HTTP {resp.status}): {url}")
                    continue
                if "html" not in (resp.headers.get("content-type", "html") if resp else "html"):
                    continue
                if not capture(page, url, depth):
                    continue
                if depth < a.depth:
                    for link in page.evaluate(LINKS_JS):
                        n = norm(link)
                        lp = urlparse(n)
                        if (n in seen or lp.netloc != host or SKIP_LINK.search(lp.path)
                                or (exclude and exclude.search(n)) or (a.same_prefix and not lp.path.startswith(prefix))):
                            continue
                        seen.add(n)
                        queue.append((n, depth + 1))
            except Exception as e:  # noqa: BLE001 - one broken page must not stop the capture
                print(f"[snapshot] failed: {url} ({type(e).__name__}: {str(e)[:120]})")
            finally:
                page.close()
            if queue and len(pages) < a.max_pages:
                time.sleep(a.delay)

        if not pages:
            raise SystemExit("No page could be captured.")

        # -------------------------------------------------- assets: CSS rewriting and anything CSS still needs
        local: dict[str, str] = {}                     # asset URL -> file name in assets/

        def fetch(url: str) -> bool:
            if url in store:
                return True
            try:
                r = ctx.request.get(url, timeout=20000)
                body = r.body() if r.ok else b""
                if r.ok and 0 < len(body) <= MAX_ASSET_BYTES:
                    store[url] = (r.headers.get("content-type", ""), body)
                    return True
            except Exception:  # noqa: BLE001
                pass
            return False

        def css_rewrite(css: str, base: str) -> str:
            def url_sub(m):
                u = m.group(2).strip()
                if u.startswith(("data:", "#")):
                    return m.group(0)
                full = urljoin(base, u)
                return f'url("{save_asset(full)}")'
            css = re.sub(r"url\(\s*(['\"]?)([^'\")]+)\1\s*\)", url_sub, css)
            return re.sub(r"@import\s+(['\"])([^'\"]+)\1", lambda m: f'@import "{save_asset(urljoin(base, m.group(2)))}"', css)

        def save_asset(url: str) -> str:
            """Local file name (relative to assets/) or the original URL if it could not be stored."""
            if url in local:
                return local[url]
            if not fetch(url):
                return url
            ctype, body = store[url]
            name = asset_name(url, ctype)
            local[url] = name                          # set first: CSS files can refer to each other
            if "css" in ctype or name.endswith(".css"):
                body = css_rewrite(body.decode("utf-8", "replace"), url).encode("utf-8")
            (out / "assets" / name).write_bytes(body)
            return name

        # -------------------------------------------------- pages: local file names and link rewriting
        used: set[str] = set()
        files = {}
        for i, pg in enumerate(pages):
            files[pg["url"]] = "index.html" if i == 0 else slug(pg["url"], used | {"index.html"})
            used.add(files[pg["url"]])
            files.setdefault(pg["asked"], files[pg["url"]])

        def page_sub(m):
            u, frag = urldefrag(m.group(1))
            f = files.get(norm(u))
            return (f + (f"#{frag}" if frag else "")) if f else m.group(1)

        missing = 0
        for pg in pages:
            html = re.sub(r"__PAGE__\(([^)\s\"']+)\)", page_sub, pg["html"])

            def asset_sub(m):
                nonlocal missing
                name = save_asset(m.group(1))
                if name == m.group(1):
                    missing += 1
                    return name
                return "assets/" + name
            html = re.sub(r"__ASSET__\(([^)\s\"']+)\)", asset_sub, html)
            (out / files[pg["url"]]).write_text(html, encoding="utf-8")
        browser.close()

    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    cfg = {"title": f"{pages[0]['title'] or host} (snapshot)", "live_default": False,
           "source": start, "captured": date.today().isoformat(), "pages": {v: k for k, v in files.items() if k == norm(k)}}
    (out / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[snapshot] saved {len(pages)} page(s), {len(local)} assets, {size / 1e6:.1f} MB to {out}")
    if missing:
        print(f"[snapshot] {missing} references could not be stored locally and still point to the real site")
    print(f"[snapshot] show it: python apps/live/server.py, then choose \"{cfg['title']}\" on the start screen")


if __name__ == "__main__":
    sys.exit(main())
