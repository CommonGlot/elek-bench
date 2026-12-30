"""Label elek-bench pages with Claude and export them for Hugging Face.

Usage: python label.py label PAGES.jsonl OUT_DIR MODEL [--limit N] [--workers W]
       python label.py useful PAGES.jsonl OUT_DIR MODEL [--workers W]
       python label.py export OUT_DIR PAGES.jsonl:LABEL_DIR:HTML_DIR [...]
label: Claude (Anthropic Messages API; ANTHROPIC_BASE_URL, ANTHROPIC_API_KEY) picks the main-content blocks of each
page (pages.jsonl from pages.py). Writes LABEL_DIR/<file_id>.json with the block ids, page type and token use;
pages already labelled are skipped.
useful: scores elek's extracted text 0-3 as text data (the useful_score column; claude-opus-5-5 was used).
export: one parquet file per split (the page's "split" field) with html, blocks, main_ids and main_content
(the chosen blocks joined by blank lines, each text once)."""
import argparse, collections, concurrent.futures as cf, json, os, re, time, urllib.request
SPEC = """You label web pages for a benchmark of main-content extraction. The page is given as numbered text blocks in page order.
Pick the blocks that form the page's main content: what a reader came to this page for.

Main content:
- the page's headline or title as shown on the page, and the body of the article, post, story, documentation, recipe or announcement;
- on product pages: product name, description, specifications, price and availability;
- on forum threads and Q&A pages: the question and every post or answer, with their text;
- on listing, category, search or archive pages: the listed items (their titles, short texts, prices), since the list is what the page is for;
- tables, lists, code and formulas that belong to the main text;
- pages that are mainly code, data, URL lists, HTML source or math: that code or data is the main content.

Not main content: navigation, menus, breadcrumbs, headers and footers, cookie and consent notices, login and account links,
search boxes, ads, share and social buttons, related or recommended links, tag clouds, newsletter forms, sidebars and widgets,
copyright and legal footers, contact details in the footer, page counters, "read more" links, and user comments under articles
(comments are main content only on forum and Q&A pages).

Pages are in any language and script. Decide by what each block is on the page, never by its language. Long blocks are shortened
with " … ". Reply with JSON only: {"type": "<article|product|forum|qa|listing|docs|code|data|other>", "main": "<block ids as ranges, e.g. 3-17,20,24-30; empty if none>"}"""
def page_text(p, per=400, total=60000):
    out, n = [], 0
    for i, b in enumerate(p["blocks"]):
        b = re.sub(r"\s+", " ", b).strip()
        if len(b) > per: b = b[:per * 2 // 3] + " … " + b[-per // 3:]
        line = "[%d] %s" % (i, b); n += len(line)
        if n > total: out.append("[%d-%d] (more blocks not shown)" % (i, len(p["blocks"]) - 1)); break
        out.append(line)
    return "URL: %s\nHTML title: %s\n\n%s" % (p["url"], p["title"], "\n".join(out))
def call(model, text, tries=6, system=None, max_tokens=3000):
    body = {"model": model, "max_tokens": max_tokens, "system": system or SPEC, "messages": [{"role": "user", "content": text}]}
    url = os.environ["ANTHROPIC_BASE_URL"].rstrip("/") + "/v1/messages"
    h = {"content-type": "application/json", "x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"}
    for t in range(tries):
        try: return json.load(urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode(), h), timeout=300))
        except Exception as e:
            err = str(e); time.sleep(5 * 2 ** t)
    raise RuntimeError(err)
def ranges(s, n):
    ids = set()
    for part in re.findall(r"\d+\s*-\s*\d+|\d+", s or ""):
        a, _, b = part.partition("-"); a = int(a); b = int(b) if b else a
        ids.update(i for i in range(a, b + 1) if i < n)
    return sorted(ids)
def one(p, a):
    f = os.path.join(a.out, p["file_id"] + ".json")
    if os.path.exists(f): return None
    d = call(a.model, page_text(p))
    txt = "".join(c.get("text", "") for c in d["content"] if c.get("type") == "text")
    m = re.search(r"\{.*\}", txt, re.S)
    try: j = json.loads(m.group(0))
    except Exception: j = {"type": "error", "main": ""}
    r = {"file_id": p["file_id"], "model": a.model, "type": j.get("type"), "main_ids": ranges(j.get("main", ""), len(p["blocks"])),
         "raw": txt, "usage": d.get("usage")}
    json.dump(r, open(f, "w"), ensure_ascii=False); return r["usage"]


USEFUL_SPEC = """You judge web pages for a multilingual pretraining corpus. You get the URL, the HTML title and the text an extractor took
from the page (long texts are cut in the middle, marked " [...] "). Decide whether this text is useful training data.

Score:
3 = good: coherent, substantive text a reader can learn from or enjoy: articles, news, stories, essays, encyclopedic or
    educational text, documentation, tutorials, forum threads and Q&A with real content, reviews, laws and official texts,
    religious and literary texts, poetry, recipes, product pages with real descriptive text, code or math with explanation.
2 = some value: real human text, but thin or mostly formulaic: short announcements, a few sentences of description,
    listings whose items have real short texts, data or code without explanation.
1 = little value: mostly boilerplate, navigation, lists of links or titles, tag clouds, contact or login pages, cookie or
    error notices, keyword or SEO spam, auto-generated filler, near-empty templates, text broken by wrong encoding.
0 = nothing: empty, error page, parked domain, placeholder, or gibberish.

Rules:
- Every language and script counts the same. Never lower a score because of the language, a small language, mixed
  languages, a dialect or a spelling. Judge only what the text is.
- Do not judge topic, opinions or safety; judge only whether the text is real, coherent content.
- Judge the text you get, not what the page might contain.

Reply with JSON only: {"score": 0-3, "reason": "<at most 12 English words>"}"""
def useful_text(p, head=3000, tail=1000):
    t = re.sub(r"[ \t]+", " ", p["text"]).strip()
    if len(t) > head + tail: t = t[:head] + " [...] " + t[-tail:]
    return "URL: %s\nHTML title: %s\n\nText:\n%s" % (p["url"], p["title"], t or "(empty)")
def useful_one(p, a):
    f = os.path.join(a.out, p["file_id"] + ".json")
    if os.path.exists(f): return None
    d = call(a.model, useful_text(p), system=USEFUL_SPEC, max_tokens=600)
    txt = "".join(c.get("text", "") for c in d["content"] if c.get("type") == "text")
    m = re.search(r"\{.*\}", txt, re.S)
    try: j = json.loads(m.group(0)); s = int(j["score"])
    except Exception: j, s = {}, -1
    json.dump({"file_id": p["file_id"], "model": a.model, "score": s, "reason": j.get("reason", ""), "raw": txt, "stop_reason": d.get("stop_reason"), "usage": d.get("usage")},
              open(f, "w"), ensure_ascii=False)
    return d.get("usage")

N = lambda s: re.sub(r"[\s#*>|`_\-]+", " ", s).strip().lower()


def export(out, sets):
    import pyarrow as pa, pyarrow.parquet as pq
    rows = collections.defaultdict(list)
    for s in sets:
        pj, ld, hd = s.split(":")
        for l in open(pj, encoding="utf-8"):
            p = json.loads(l); lab = json.load(open(os.path.join(ld, p["file_id"] + ".json"))); b = p["blocks"]
            seen, keep = set(), []
            for i in lab["main_ids"]:
                if N(b[i]) not in seen:
                    keep.append(b[i]); seen.add(N(b[i]))
            split = p.get("split", "train")
            rows[split].append({"file_id": p["file_id"], "split": split, "url": p["url"], "language": p["language"], "second": p["second"],
                                "page_type": lab["type"], "labelled_by": lab["model"], "main_content": "\n\n".join(keep),
                                "blocks": b, "main_ids": lab["main_ids"], "html": open(os.path.join(hd, p["file_id"] + ".html"), "rb").read()})
    os.makedirs(out, exist_ok=True)
    for s, r in rows.items():
        pq.write_table(pa.Table.from_pylist(r), os.path.join(out, s + ".parquet"), compression="zstd", row_group_size=200)
        print(s, len(r), "pages,", sum(not x["main_content"].strip() for x in r), "without main content")


def label(a):
    os.makedirs(a.out, exist_ok=True)
    P = [json.loads(l) for l in open(a.pages, encoding="utf-8")][:a.limit]
    tin = tout = done = 0
    with cf.ThreadPoolExecutor(a.workers) as ex:
        for fut in cf.as_completed([ex.submit(useful_one if a.cmd == "useful" else one, p, a) for p in P]):
            try:
                u = fut.result()
            except Exception as e:
                print("ERR", str(e)[:200], flush=True); continue
            if u:
                tin += u["input_tokens"]; tout += u["output_tokens"]; done += 1
            if done and done % 50 == 0:
                print(done, "in", tin, "out", tout, flush=True)
    print("done", done, "in", tin, "out", tout)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("label"); s.add_argument("pages"); s.add_argument("out"); s.add_argument("model")
    s.add_argument("--limit", type=int); s.add_argument("--workers", type=int, default=8)
    s = sub.add_parser("useful", help="score elek's text of each page 0-3 (PAGES.jsonl: file_id, url, title, text)")
    s.add_argument("pages"); s.add_argument("out"); s.add_argument("model")
    s.add_argument("--limit", type=int); s.add_argument("--workers", type=int, default=8)
    s = sub.add_parser("export"); s.add_argument("out"); s.add_argument("sets", nargs="+", help="PAGES.jsonl:LABEL_DIR:HTML_DIR")
    a = ap.parse_args()
    export(a.out, a.sets) if a.cmd == "export" else label(a)
