"""Build the Claude-gold set: pick the capture whose elek blocks equal the labelled blocks, write html + ground truth.
Usage: llm_prep.py PAGES.jsonl FETCHED.pkl LABEL_DIR OUT_DIR"""
import sys, json, pickle, zlib, re, os, collections, difflib
import elek
PJ, FP, LD, OUT = sys.argv[1:5]
N = lambda s: re.sub(r"[\s#*>|`_\-]+", " ", s).strip().lower()
def blocks(h): return [x[1] for x in elek.features(h) if len(N(x[1])) >= 2]
F = pickle.load(open(FP, "rb")); st = collections.Counter()
for line in open(PJ, encoding="utf-8"):
    p = json.loads(line); lab = json.load(open(os.path.join(LD, p["file_id"] + ".json")))
    best, br = None, -1
    for f, z in F.get(p["file_id"], []):
        h = zlib.decompress(z); b = blocks(h)
        r = 1.0 if b == p["blocks"] else difflib.SequenceMatcher(None, b, p["blocks"], autojunk=False).ratio()
        if r > br: best, br = (h, b), r
    if best is None: st["not fetched"] += 1; continue
    if br < 1.0: st["blocks differ"] += 1; continue
    h, b = best; st["exact"] += 1
    seen, keep = set(), []
    for i in lab["main_ids"]:
        n = N(b[i])
        if n not in seen: keep.append(b[i]); seen.add(n)
    for d in ("html", "ground-truth"): os.makedirs(os.path.join(OUT, p["split"], d), exist_ok=True)
    open(os.path.join(OUT, p["split"], "html", p["file_id"] + ".html"), "wb").write(h)
    json.dump({"url": p["url"], "file_id": p["file_id"], "language": p["language"], "second": p["second"], "page_type": lab["type"],
               "main_content": "\n\n".join(keep), "with": [], "without": [], "labelled_by": lab["model"]},
              open(os.path.join(OUT, p["split"], "ground-truth", p["file_id"] + ".json"), "w"), ensure_ascii=False, indent=1)
print(dict(st))
