"""Fetch the HTML of given URLs from one Common Crawl crawl via the zipnum index (cluster.idx + byte ranges).
Usage: fetch_pages.py CLUSTER_IDX PAGES.jsonl OUT.pkl   (PAGES.jsonl: one JSON object with "file_id" and "url" per line)
Keeps every capture of the exact URL (status 200), so the caller can pick the one it needs. 4 threads, long back-off."""
import sys, bisect, gzip, json, pickle, zlib, time, os
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from concurrent.futures import ThreadPoolExecutor
CRAWL = "CC-MAIN-2026-51"; B = "https://data.commoncrawl.org/"
P = [json.loads(l) for l in open(sys.argv[2], encoding="utf-8")]
keys, locs = [], []
for line in open(sys.argv[1]):
    k, f, off, ln, _ = line.rstrip("\n").split("\t"); keys.append(k.split(" ")[0]); locs.append((f, int(off), int(ln)))
def get(url, a, b, tries=6):
    for t in range(tries):
        try:
            return urlopen(Request(url, headers={"Range": "bytes=%d-%d" % (a, b - 1), "User-Agent": "cc-research-fetch"}), timeout=60).read()
        except Exception as e:
            time.sleep(60 * (t + 1) if getattr(e, "code", 0) in (403, 429, 503) else 2 ** t)
    return None
def surt(h):
    h = h.lower()
    if h.startswith("www."): h = h[4:]
    return ",".join(reversed(h.split("."))) + ")/"
def warc_html(f, off, ln):
    raw = get(B + f, off, off + ln)
    if not raw: return None
    parts = gzip.decompress(raw).split(b"\r\n\r\n", 2)
    return parts[2] if len(parts) == 3 else None
def work(p):
    url = p["url"]; host = urlsplit(url).hostname
    s = surt(host); j = max(bisect.bisect_left(keys, s) - 1, 0)
    cand = []
    for blk in range(j, min(j + 40, len(locs))):
        f, off, ln = locs[blk]
        raw = get(B + "cc-index/collections/%s/indexes/%s" % (CRAWL, f), off, off + ln)
        if raw:
            for line in zlib.decompress(raw, 16 + zlib.MAX_WBITS).decode("utf-8", "replace").split("\n"):
                if not line.startswith(s): continue
                try: d = json.loads(line.split(" ", 2)[2])
                except Exception: continue
                if d.get("url") == url and d.get("status") == "200": cand.append(d)
        if blk < len(keys) - 1 and keys[blk + 1] > s + "\uffff": break
    out = []
    for d in cand[:4]:
        h = warc_html(d["filename"], int(d["offset"]), int(d["length"]))
        if h: out.append((d["filename"], zlib.compress(h)))
    return p["file_id"], out
part = sys.argv[3] + ".partial"
res = pickle.load(open(part, "rb")) if os.path.exists(part) else {}
todo = [p for p in P if p["file_id"] not in res]; t0 = time.time(); print("todo", len(todo), flush=True)
with ThreadPoolExecutor(4) as ex:
    for k, (fid, out) in enumerate(ex.map(work, todo)):
        res[fid] = out
        if k % 200 == 0:
            print(k, "%.0fs" % (time.time() - t0), "found", sum(1 for v in res.values() if v), flush=True); pickle.dump(res, open(part, "wb"))
pickle.dump(res, open(sys.argv[3], "wb")); print("DONE", len(res), sum(1 for v in res.values() if v))
