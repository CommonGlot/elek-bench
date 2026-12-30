"""Label main-content blocks of elek-bench pages with an LLM (Anthropic Messages API).
Usage: llm_label.py PAGES.jsonl OUT_DIR MODEL [--limit N] [--workers W]
Reads ANTHROPIC_BASE_URL and ANTHROPIC_API_KEY. Writes OUT_DIR/<file_id>.json with the chosen block ids, page type
and token usage; pages already in OUT_DIR are skipped."""
import os, sys, json, re, time, argparse, urllib.request, concurrent.futures as cf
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
def call(model, text, tries=6):
    body = {"model": model, "max_tokens": 3000, "system": SPEC, "messages": [{"role": "user", "content": text}]}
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
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("pages"); ap.add_argument("out"); ap.add_argument("model")
    ap.add_argument("--limit", type=int); ap.add_argument("--workers", type=int, default=8); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    P = [json.loads(l) for l in open(a.pages, encoding="utf-8")][:a.limit]
    tin = tout = done = 0
    with cf.ThreadPoolExecutor(a.workers) as ex:
        for fut in cf.as_completed([ex.submit(one, p, a) for p in P]):
            try: u = fut.result()
            except Exception as e: print("ERR", str(e)[:200], flush=True); continue
            if u: tin += u["input_tokens"]; tout += u["output_tokens"]; done += 1
            if done and done % 50 == 0: print(done, "in", tin, "out", tout, flush=True)
    print("done", done, "in", tin, "out", tout)
