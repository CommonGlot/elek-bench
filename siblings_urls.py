"""Up to 3 other pages of the same host from the same crawl, for each host of the training sample.
Uses the zipnum CDX shards (cluster.idx + byte ranges) and WARC byte ranges on data.commoncrawl.org.
Usage: siblings_urls.py CLUSTER_IDX PAGES.pkl OUT.pkl   (PAGES.pkl: list of dicts with "url")"""
import sys, bisect, gzip, json, pickle, zlib, time, io, numpy as np, threading
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from concurrent.futures import ThreadPoolExecutor
CRAWL = "CC-MAIN-2026-51"; B = "https://data.commoncrawl.org/"
SEL = pickle.load(open(sys.argv[2], "rb")); r = {"url": [p["url"] for p in SEL]}
pages = list(range(len(SEL))); print("pages", len(pages), flush=True)
keys, locs = [], []
for line in open(sys.argv[1]):
    k, f, off, ln, _ = line.rstrip("\n").split("\t"); keys.append(k.split(" ")[0]); locs.append((f, int(off), int(ln)))
def get(url, a, b, tries=6):
    for t in range(tries):
        try:
            return urlopen(Request(url, headers={"Range": "bytes=%d-%d" % (a, b - 1), "User-Agent": "cc-research-fetch"}), timeout=60).read()
        except Exception as e:
            code = getattr(e, "code", 0)
            time.sleep(60 * (t + 1) if code in (403, 429, 503) else 2 ** t)
    return None
def surt(h):
    h = h.lower()
    if h.startswith("www."): h = h[4:]
    return ",".join(reversed(h.split("."))) + ")/"
def warc_html(f, off, ln):
    raw = get(B + f, off, off + ln)
    if not raw: return None
    rec = gzip.decompress(raw)
    parts = rec.split(b"\r\n\r\n", 2)
    return parts[2] if len(parts) == 3 else None
def work(i):
    url = r["url"][i]; host = urlsplit(url).hostname
    if not host: return i, []
    s = surt(host); j = max(bisect.bisect_left(keys, s) - 1, 0)
    cand = []
    for blk in (j, j + 1):
        if blk >= len(locs): break
        f, off, ln = locs[blk]
        raw = get(B + "cc-index/collections/%s/indexes/%s" % (CRAWL, f), off, off + ln)
        if not raw: continue
        for line in zlib.decompress(raw, 16 + zlib.MAX_WBITS).decode("utf-8", "replace").split("\n"):
            if not line.startswith(s): continue
            try: d = json.loads(line.split(" ", 2)[2])
            except Exception: continue
            if d.get("status") == "200" and "html" in d.get("mime", "") and urlsplit(d["url"]).hostname == host and d["url"] != url:
                cand.append(d)
        if blk < len(keys) - 1 and keys[blk + 1] > s + "\uffff": break
    seen, out = set(), []
    pick = [cand[k] for k in np.linspace(0, len(cand) - 1, min(len(cand), 6)).astype(int)] if cand else []
    for d in pick:
        if d["url"] in seen or len(out) >= 3: continue
        seen.add(d["url"])
        h = warc_html(d["filename"], int(d["offset"]), int(d["length"]))
        if h: out.append((d["url"], zlib.compress(h)))
    return i, out
import os
part = sys.argv[3] + ".partial"
res = pickle.load(open(part, "rb")) if os.path.exists(part) else {}
todo = [i for i in pages if i not in res]; t0 = time.time(); print("todo", len(todo), flush=True)
with ThreadPoolExecutor(4) as ex:
    for k, (i, out) in enumerate(ex.map(work, todo)):
        res[i] = out
        if k % 500 == 0:
            print(k, "%.0fs" % (time.time() - t0), "with siblings", sum(1 for v in res.values() if v), flush=True)
            pickle.dump(res, open(part, "wb"))
pickle.dump(res, open(sys.argv[3], "wb")); print("DONE", len(res), sum(1 for v in res.values() if v))
