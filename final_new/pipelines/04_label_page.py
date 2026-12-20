"""Step 4: an LLM reads the page's element list and labels every element (once per page, not per person).

    python pipelines/04_label_page.py --page laptops                          # local model via Ollama (free)
    python pipelines/04_label_page.py --page laptops --model qwen2.5:14b      # a bigger local model
    python pipelines/04_label_page.py --page laptops --backend hf --model Qwen/Qwen2.5-7B-Instruct   # Hugging Face API (HF_TOKEN)
    python pipelines/04_label_page.py --page laptops --backend manual         # paste the prompt into a chat model yourself

Needs webapps/<page>/inventory.json (open http://127.0.0.1:8000/inventory with the recording app running).

Every element gets:
  role       a general interface role that exists on any web app (ROLES below); this is what makes
             the attention results comparable between different apps
  option     which of the page's options it belongs to (e.g. which laptop), from the page's
             "choose" buttons; empty for elements that belong to no option
  attribute  which questionnaire item it is about (e.g. Price, Battery life), or empty
  meaning    a few words on what it is on this page
Writes webapps/<page>/labels_llm.csv (used by step 5) and labels_human_TEMPLATE.csv (for checking
the LLM against people: two people fill in the role column independently, see README).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import socket
import time
import urllib.request
from pathlib import Path

import pandas as pd

ROLES = {
    "heading": "page title, section titles, product names used as titles",
    "navigation": "logo, menus, navigation links, breadcrumbs, search box, cart, footer links",
    "body_text": "sentences and paragraphs that describe or explain",
    "image_media": "pictures, illustrations, icons, video",
    "price": "prices, old prices, monthly payments, fees",
    "spec_data": "specifications and feature values (e.g. 16 GB, 1.6 kg), comparison table cells and headers",
    "rating_review": "star ratings, scores, review texts, testimonials",
    "button_cta": "buttons and calls to action",
    "form_input": "text fields, checkboxes, drop-down lists",
    "ad_promo": "advertising, sponsored content, promotional banners, badges such as 'Sale' or 'Best seller', discount codes",
    "fine_print": "small print, legal notes, disclaimers, footnotes, conditions",
    "other": "anything that fits none of the above",
}
HERE = Path(__file__).resolve().parents[1]


def element_line(e: dict) -> str:
    x, y, w, h = e["page_box"]
    flags = [f for f, on in (("bold", e.get("bold")), ("fixed-on-screen", e.get("fixed")), ("hidden-until-opened", e.get("hidden_initially"))) if on]
    extra = "".join(f" {k}={e[k]!r}" for k in ("input_type", "href", "aria", "choice") if e.get(k))
    return (f'{e["key"]} | <{e["tag"]}>{extra} | "{e["text"][:120]}" | at x={x} y={y} size {w}x{h} | '
            f'font {e.get("font_px", 0):.0f}px {" ".join(flags)} | inside: {e.get("context", "")}')


def outline(inv: dict) -> str:
    """Where each option's choose-button and each heading is: context for batches that do not contain them."""
    lines = []
    for e in inv["elements"]:
        x, y, w, h = e["page_box"]
        if e.get("choice"):
            lines.append(f'- the choose-button of option "{e["choice"]}" is at x={x}..{x + w}, y={y}')
        elif e["tag"] in ("h1", "h2", "h3") and not e.get("hidden_initially"):
            lines.append(f'- heading "{e["text"][:60]}" at x={x}..{x + w}, y={y}')
    return "\n".join(lines)


def build_prompt(inv: dict, cfg: dict, elements: list[dict], options: list[str], attributes: list[str]) -> str:
    roles = "\n".join(f"- {k}: {v}" for k, v in ROLES.items())
    return f"""You are labelling the elements of a web page for an eye-tracking study.

Page: "{inv.get('title', '')}" ({cfg.get('title', '')}). Page size {inv.get('page_w')}x{inv.get('page_h')} px,
the screen shows {inv.get('vw')}x{inv.get('vh')} px at a time (everything below y={inv.get('vh')} needs scrolling).
Task the users were given: {re.sub('<[^>]+>', '', cfg.get('goal_instruction', ''))}

Page outline (where the options and sections are):
{outline(inv)}

Each line below is one element: key | tag | text | position on the page | font | the elements it is inside.

For EVERY element, give:
1. "role": exactly one of these general interface roles:
{roles}
2. "option": which of these options the element belongs to (use the position on the page: elements of one option
   sit together, e.g. in one product card or one table column), or "none" if it belongs to none or to several:
   {json.dumps(options)}
3. "attribute": which of these things the element tells the user about, or "none":
   {json.dumps(attributes)}
4. "meaning": what the element is on this page, in at most 8 words.

Answer with JSON only, no other text, in this form:
{{"elements": [{{"key": "...", "role": "...", "option": "none", "attribute": "none", "meaning": "..."}}, ...]}}
Include every key exactly once.

Elements:
""" + "\n".join(element_line(e) for e in elements)


def schema(options: list[str], attributes: list[str]) -> dict:
    return {"type": "object", "required": ["elements"], "properties": {"elements": {"type": "array", "items": {
        "type": "object", "required": ["key", "role", "option", "attribute", "meaning"],
        "properties": {"key": {"type": "string"}, "role": {"type": "string", "enum": list(ROLES)},
                       "option": {"type": "string", "enum": options + ["none"]},
                       "attribute": {"type": "string", "enum": attributes + ["none"]},
                       "meaning": {"type": "string"}}}}}}


def parse_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    i, j = text.find("{"), text.rfind("}")
    return json.loads(text[i:j + 1])


def post(url: str, body: dict, headers: dict, timeout: int) -> dict:
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def ask_ollama(prompt: str, model: str, sch: dict, host: str, timeout: int) -> dict:
    r = post(f"{host}/api/chat", {"model": model, "stream": False, "format": sch, "keep_alive": "30m",
                                  "options": {"temperature": 0, "seed": 1, "num_ctx": 8192},
                                  "messages": [{"role": "user", "content": prompt}]}, {}, timeout)
    return parse_json(r["message"]["content"])


def ask_hf(prompt: str, model: str, timeout: int) -> dict:
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        raise SystemExit("Set HF_TOKEN first (a Hugging Face access token): $env:HF_TOKEN=\"hf_...\"")
    r = post("https://router.huggingface.co/v1/chat/completions",
             {"model": model, "temperature": 0, "max_tokens": 8000, "messages": [{"role": "user", "content": prompt}]},
             {"Authorization": f"Bearer {tok}"}, timeout)
    return parse_json(r["choices"][0]["message"]["content"])


def clean(rows: list[dict], keys: set[str], options: list[str], attributes: list[str]) -> dict:
    out = {}
    for r in rows:
        k = str(r.get("key", ""))
        if k not in keys or k in out:
            continue
        role = r.get("role") if r.get("role") in ROLES else "other"
        opt = r.get("option") if r.get("option") in options else None
        att = r.get("attribute") if r.get("attribute") in attributes else None
        out[k] = {"role": role, "option": opt, "attribute": att, "meaning": str(r.get("meaning", ""))[:80]}
    return out


HOW_TO = [
    "Labelling the elements of a web page (about 25-30 minutes)", "",
    "1. Open index.html in a browser and look at the page. Click the FAQ questions at the bottom to see the answers.",
    "2. Go to the sheet 'Labels'. Every row is one element of the page (its HTML tag and text).",
    "3. For every row, choose the role in column D from the drop-down list. The sheet 'Roles' explains each role.",
    "4. Label what the element IS on the page, not what it is about: 'Best seller' on a product card is a badge (ad_promo).",
    "5. Some rows are small parts of a bigger element (the stars inside a rating, a currency next to a price): label the part itself.",
    "6. If two roles seem to fit, pick the one a typical visitor would notice it as. Use 'other' if nothing fits. Do not leave rows empty.",
    "7. Do not sort, add or delete rows, and do not change columns A-C.",
    "8. Work alone: do not look at anyone else's labels.",
    "9. Save the file (keep it as .xlsx) and send it back.",
]


def write_xlsx_template(path: Path, rows: pd.DataFrame) -> bool:
    """The same template as an Excel file with a drop-down list of roles (needs openpyxl)."""
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font, PatternFill
        from openpyxl.worksheet.datavalidation import DataValidation
    except ImportError:
        return False
    wb = Workbook()
    how = wb.active
    how.title = "How to"
    for i, line in enumerate(HOW_TO, 1):
        how.cell(i, 1, line)
    how["A1"].font = Font(bold=True, size=13)
    how.column_dimensions["A"].width = 120
    rs = wb.create_sheet("Roles")
    rs.append(["role", "use it for"])
    for r in ROLES.items():
        rs.append(list(r))
    for c in rs[1]:
        c.font = Font(bold=True)
    rs.column_dimensions["A"].width, rs.column_dimensions["B"].width = 16, 100
    ws = wb.create_sheet("Labels")
    ws.append(["key", "tag", "text", "role"])
    for _, r in rows.iterrows():
        ws.append([str(r.key), r.tag, r.text, ""])
    for c in ws[1]:
        c.font, c.fill = Font(bold=True, color="FFFFFF"), PatternFill("solid", fgColor="305496")
    for i in range(2, ws.max_row + 1):
        ws.cell(i, 1).number_format = "@"                     # keys stay text (Excel would turn 1.0 into 1)
        ws.cell(i, 4).fill = PatternFill("solid", fgColor="FFF2CC")
    ws.freeze_panes = "A2"
    for col, w in zip("ABCD", (14, 10, 85, 18)):
        ws.column_dimensions[col].width = w
    dv = DataValidation(type="list", formula1=f"=Roles!$A$2:$A${len(ROLES) + 1}", allow_blank=True, showErrorMessage=True,
                        errorTitle="Not a role", error="Choose a role from the list (see the sheet 'Roles').")
    ws.add_data_validation(dv)
    dv.add(f"D2:D{ws.max_row}")
    wb.active = 2
    wb.save(path)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--page", required=True, help="folder name in webapps/")
    ap.add_argument("--backend", choices=["ollama", "hf", "manual"], default="ollama")
    ap.add_argument("--model", default=None, help="ollama: qwen2.5:7b (default); hf: Qwen/Qwen2.5-7B-Instruct (default)")
    ap.add_argument("--batch", type=int, default=20, help="elements per request (ollama/hf)")
    ap.add_argument("--timeout", type=int, default=3600, help="seconds to wait for one request")
    ap.add_argument("--fresh", action="store_true", help="ignore labels saved by an earlier, interrupted run")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--webapps", default=str(HERE / "webapps"))
    a = ap.parse_args()
    d = Path(a.webapps) / a.page
    if not (d / "inventory.json").exists():
        raise SystemExit(f"{d / 'inventory.json'} not found. Run the recording app and open http://127.0.0.1:8000/inventory first.")
    inv = json.loads((d / "inventory.json").read_text(encoding="utf-8"))
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    els = inv["elements"]
    options = sorted({e["choice"] for e in els if e.get("choice")})
    attributes = (cfg.get("questionnaire") or {}).get("items", [])
    keys = {e["key"] for e in els}
    model = a.model or {"ollama": "qwen2.5:7b", "hf": "Qwen/Qwen2.5-7B-Instruct", "manual": "manual"}[a.backend]
    print(f"[label] {a.page}: {len(els)} elements, {len(options)} options, {len(attributes)} attributes, backend {a.backend} ({model})")

    labels: dict = {}
    if a.backend == "manual":
        reply = d / "llm_reply.json"
        if not reply.exists():
            (d / "llm_prompt.txt").write_text(build_prompt(inv, cfg, els, options, attributes), encoding="utf-8")
            print(f"[label] wrote {d / 'llm_prompt.txt'}\n"
                  f"  1. paste its whole text into a chat model (e.g. Claude), in a new chat\n"
                  f"  2. save the JSON answer as {reply}\n"
                  f"  3. run this command again")
            return
        labels = clean(parse_json(reply.read_text(encoding="utf-8"))["elements"], keys, options, attributes)
        model = "manual (chat)"
    else:
        # labels are saved after every batch, so an interrupted run continues where it stopped
        cache = d / f"llm_progress_{re.sub(r'[^A-Za-z0-9._-]', '_', model)}.json"
        if cache.exists() and not a.fresh:
            labels = {k: v for k, v in json.loads(cache.read_text(encoding="utf-8")).items() if k in keys}
            print(f"[label] continuing: {len(labels)} elements were labelled in an earlier run ({cache.name})")
        for attempt in range(2):                         # second round only for elements the model skipped
            todo = [e for e in els if e["key"] not in labels]
            for i in range(0, len(todo), a.batch):
                part = todo[i:i + a.batch]
                prompt = build_prompt(inv, cfg, part, options, attributes)
                t0 = time.time()
                try:
                    res = (ask_ollama(prompt, model, schema(options, attributes), a.host, a.timeout) if a.backend == "ollama"
                           else ask_hf(prompt, model, a.timeout))
                except OSError as e:
                    if not (isinstance(e, socket.timeout) or isinstance(getattr(e, "reason", None), socket.timeout)):
                        raise SystemExit(f"[label] cannot reach the model ({e}). Is Ollama running (start the Ollama app)? "
                                         f"Did you run 'ollama pull {model}'?")
                    raise SystemExit(f"[label] the model did not answer within {a.timeout} s for {len(part)} elements. "
                                     f"Try --batch {max(5, a.batch // 2)}, or a smaller model (ollama pull qwen2.5:3b, then --model qwen2.5:3b). "
                                     f"Labels so far are saved; the next run continues from them.")
                except (ValueError, KeyError) as e:
                    print(f"[label] the answer for this batch could not be read ({type(e).__name__}); it is retried later")
                    continue
                labels.update(clean(res.get("elements", []), {e["key"] for e in part}, options, attributes))
                cache.write_text(json.dumps(labels, ensure_ascii=False), encoding="utf-8")
                print(f"[label] {min(i + a.batch, len(todo))}/{len(todo)} elements sent, {len(labels)}/{len(els)} labelled "
                      f"({time.time() - t0:.0f} s for this batch)")
            if all(e["key"] in labels for e in els):
                break
    missing = [e["key"] for e in els if e["key"] not in labels]
    if missing:
        print(f"[label] WARNING: {len(missing)} elements got no label from the model; they are set to 'other'")
    rows = [{"key": e["key"], "tag": e["tag"], "text": e["text"][:80],
             **labels.get(e["key"], {"role": "other", "option": None, "attribute": None, "meaning": ""}),
             "llm": model, "unlabelled": e["key"] in missing} for e in els]
    out = pd.DataFrame(rows)
    out.to_csv(d / "labels_llm.csv", index=False, encoding="utf-8")
    tmpl = d / "labels_human_TEMPLATE.csv"
    out[["key", "tag", "text"]].assign(role="").to_csv(tmpl, index=False, encoding="utf-8")
    if write_xlsx_template(d / "labels_human_TEMPLATE.xlsx", out):
        tmpl = f"{tmpl} and {d / 'labels_human_TEMPLATE.xlsx'}"
    print(out.role.value_counts().to_string())
    print(f"[label] wrote {d / 'labels_llm.csv'} and {tmpl}")


if __name__ == "__main__":
    main()