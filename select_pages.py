"""Pick benchmark pages from the index: one page per host, hosts of the elek training sample excluded,
some text (>= 200 chars by elek rules or Resiliparse), page language from GlotLID v4 (natural-language labels,
zxx_* pages as their own group), at most CAP pages per language. Usage: select_pages.py INDEX.pkl TRAIN_RES.pkl CAP OUT.pkl"""
import sys, pickle, random, collections
idx = pickle.load(open(sys.argv[1], "rb")); cap = int(sys.argv[3])
from urllib.parse import urlsplit
train = {urlsplit(u).hostname for u in pickle.load(open(sys.argv[2], "rb"))["url"]}
random.seed(11); random.shuffle(idx)
seen, by = set(), collections.defaultdict(list)
for p in idx:
    h = p["host"]
    if not h or h in seen or h in train: continue
    if max(p["elek_chars"], p["resil_chars"]) < 200: continue
    g = p["top"] if p["zxx_page"] else p["lang"]
    if not g or len(by[g]) >= cap: continue
    seen.add(h); by[g].append(p)
sel = [p for v in by.values() for p in v]
print("pages", len(sel), "labels", len(by))
print(sorted(((len(v), k) for k, v in by.items()), reverse=True)[:40])
print("labels with < 10 pages:", sum(len(v) < 10 for v in by.values()))
pickle.dump(sel, open(sys.argv[4], "wb"))
