// Element tracking for a web page shown in a same-origin iframe (or any document).
//
// Which elements count: every visible element that is "atomic" (image, svg, button, input, link with
// text, ...) or has its own text, but not elements inside an atomic one (the text inside a button
// belongs to the button). This works on any page without page-specific rules.
//
// Stable IDs: an element's key is its path of child positions from <body> ("2.3.1.0"), so the same
// element gets the same key for every participant and in the inventory page, whatever was visible
// first. (Pages that insert content before existing elements would shift keys: use static pages.)
//
// While tracking, every 100 ms the positions of elements that intersect the screen are compared with
// the last ones and sent only if something changed (scroll, resize, opened <details>, popups ...).
(function () {
  const ATOMIC = new Set(["IMG", "SVG", "INPUT", "SELECT", "TEXTAREA", "BUTTON", "VIDEO", "CANVAS", "IFRAME"]);
  const SKIP = new Set(["SCRIPT", "STYLE", "NOSCRIPT", "META", "LINK", "TITLE", "HEAD", "TEMPLATE"]);

  function ownText(el) {
    let s = "";
    for (const n of el.childNodes) if (n.nodeType === 3) s += n.textContent;
    return s.replace(/\s+/g, " ").trim();
  }
  function shown(el, win) {
    const r = el.getBoundingClientRect();
    if (r.width < 2 || r.height < 2) return false;
    const cs = win.getComputedStyle(el);
    return cs.display !== "none" && cs.visibility !== "hidden" && parseFloat(cs.opacity) > 0.05;
  }
  function isAtomic(el) {
    const tag = el.tagName.toUpperCase();
    return ATOMIC.has(tag) || (tag === "A" && el.textContent.trim().length > 0);
  }

  // All tracked elements, in document order, as [element, key].
  function collect(doc) {
    const win = doc.defaultView, out = [];
    (function walk(el, path, inside) {
      let i = 0;
      for (const c of el.children) {
        const key = path === "" ? String(i) : path + "." + i;
        i++;
        if (SKIP.has(c.tagName.toUpperCase())) continue;
        const atomic = isAtomic(c);
        if (!inside && (atomic || ownText(c)) && shown(c, win)) out.push([c, key]);
        if (c.tagName.toUpperCase() !== "SVG") walk(c, key, inside || atomic);
      }
    })(doc.body, "", false);
    return out;
  }

  function fixedish(el, win) {                      // sticky/fixed itself or inside such a container
    for (let e = el; e && e.nodeType === 1; e = e.parentElement) {
      const p = win.getComputedStyle(e).position;
      if (p === "fixed" || p === "sticky") return true;
    }
    return false;
  }
  function context(el) {                            // a short readable path of ancestors, for the LLM
    const parts = [];
    for (let e = el.parentElement; e && e.tagName !== "BODY" && parts.length < 4; e = e.parentElement) {
      const cls = (e.getAttribute("class") || "").trim().split(/\s+/)[0];
      parts.unshift(e.tagName.toLowerCase() + (cls ? "." + cls : ""));
    }
    return parts.join(" > ");
  }
  function describe(el, key, win) {
    const r = el.getBoundingClientRect(), cs = win.getComputedStyle(el);
    const tag = el.tagName.toLowerCase();
    let text = isAtomic(el) ? el.innerText || el.textContent || "" : ownText(el);
    if (tag === "img") text = el.alt || "";
    if (tag === "svg") text = el.getAttribute("aria-label") || (el.querySelector("title") || {}).textContent || "";
    if (tag === "input" || tag === "textarea") text = el.placeholder || el.value || "";
    return {
      key, tag, text: text.replace(/\s+/g, " ").trim().slice(0, 200),
      input_type: el.getAttribute("type") || "", href: el.getAttribute("href") || "",
      choice: (el.dataset && el.dataset.choice) || "",
      aria: el.getAttribute("aria-label") || el.getAttribute("title") || "",
      context: context(el), fixed: fixedish(el, win),
      font_px: parseFloat(cs.fontSize) || 0, bold: parseInt(cs.fontWeight, 10) >= 600,
      page_box: [Math.round(r.left + win.scrollX), Math.round(r.top + win.scrollY), Math.round(r.width), Math.round(r.height)],
    };
  }

  // Full inventory (for the LLM): every element, with page coordinates.
  function inventory(doc) {
    const win = doc.defaultView;
    return {
      url: doc.location.pathname, title: doc.title,
      vw: win.innerWidth, vh: win.innerHeight, page_w: doc.documentElement.scrollWidth, page_h: doc.documentElement.scrollHeight,
      elements: collect(doc).map(([el, key]) => describe(el, key, win)),
    };
  }

  // Live tracking. log(event) receives: dom_add (new element), dom (positions), mouse, click.
  function track(doc, log, opts = {}) {
    const win = doc.defaultView;
    const ids = new Map();                          // key -> small integer used in position events
    let last = "", lastMouse = 0, blockClicks = !!opts.blockClicks, stopped = false;

    function tick() {
      if (stopped) return;
      const boxes = [];
      for (const [el, key] of collect(doc)) {
        if (!ids.has(key)) {
          ids.set(key, ids.size);
          log({ type: "dom_add", i: ids.get(key), ...describe(el, key, win) });
        }
        const r = el.getBoundingClientRect();
        if (r.bottom < 0 || r.right < 0 || r.top > win.innerHeight || r.left > win.innerWidth) continue;
        boxes.push([ids.get(key), Math.round(r.left), Math.round(r.top), Math.round(r.width), Math.round(r.height)]);
      }
      const snap = JSON.stringify(boxes) + win.scrollX + "," + win.scrollY;
      if (snap !== last) {
        last = snap;
        log({ type: "dom", sx: Math.round(win.scrollX), sy: Math.round(win.scrollY), vw: win.innerWidth, vh: win.innerHeight, b: boxes });
      }
    }
    const timer = setInterval(tick, 100);
    tick();

    function keyOf(target) {
      const keys = new Map(collect(doc));
      for (let e = target; e && e.nodeType === 1; e = e.parentElement) if (keys.has(e)) return keys.get(e);
      return null;
    }
    function onMove(e) {
      const now = performance.now();
      if (now - lastMouse < 100) return;
      lastMouse = now;
      log({ type: "mouse", x: e.clientX, y: e.clientY });
    }
    function onClick(e) {
      const choiceEl = opts.choiceSelector ? e.target.closest(opts.choiceSelector) : null;
      const link = e.target.closest("a[href]");
      log({ type: "click", x: e.clientX, y: e.clientY, key: keyOf(e.target), blocked: blockClicks,
            choice: !blockClicks && choiceEl ? (choiceEl.dataset.choice || choiceEl.textContent.trim()) : null });
      if (blockClicks || (link && !link.getAttribute("href").startsWith("#"))) { e.preventDefault(); e.stopPropagation(); }
      if (blockClicks) return;
      if (choiceEl && opts.onChoice) opts.onChoice(choiceEl.dataset.choice || choiceEl.textContent.trim());
    }
    function onSubmit(e) { e.preventDefault(); }
    doc.addEventListener("mousemove", onMove, true);
    doc.addEventListener("click", onClick, true);
    doc.addEventListener("submit", onSubmit, true);
    return {
      stop() {
        stopped = true; clearInterval(timer);
        doc.removeEventListener("mousemove", onMove, true);
        doc.removeEventListener("click", onClick, true);
        doc.removeEventListener("submit", onSubmit, true);
      },
    };
  }

  window.WebTask = { collect, inventory, track };
})();
