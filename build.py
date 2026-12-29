"""Build the silver benchmark from selected pages, their sibling pages and five extractors.
Usage: build.py WARC_DIR SEL.pkl SIBLINGS.pkl OUT_DIR
A block (elek's segmentation, all blocks) is boilerplate if its text is on >= 2 sibling pages of the host (all
siblings if fewer); siblings sharing >= 70% of the page's text are near-copies and not used. Other blocks are content if >= 3 of 5 extractors keep them: Resiliparse, Trafilatura,
rs-trafilatura, the Atlantic-CC extractor, elek rules (model=False)."""
import sys, os, re, json, zlib, pickle, hashlib, collections, random
from multiprocessing import Pool
import os
sys.path.insert(0, os.path.join(os.environ.get("ELEK_REPO", "../elek"), "bench")); import cc_compare as C  # elek checkout
import elek, trafilatura, rs_trafilatura
from resiliparse.extract.html2text import extract_plain_text
from resiliparse.parse.encoding import bytes_to_str, detect_encoding
from resiliparse.parse.html import HTMLTree
WD, SELF, SIBF, OUT = sys.argv[1:5]
SEL = pickle.load(open(SELF, "rb")); SIB = pickle.load(open(SIBF, "rb"))
N = lambda s: re.sub(r"[\s#*>|`_\-]+", " ", s).strip().lower()
NOSP = re.compile(r"[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]")
def words(t): return re.findall(r"\w+", t)
def snippet(t, rnd):
    if NOSP.search(t):
        if len(t) < 12: return None
        a = rnd.randrange(0, max(1, len(t) - 12)); return t[a:a + 12].strip()
    w = t.split()
    if len(w) < 3: return None
    n = min(len(w), rnd.randint(3, 8)); a = rnd.randrange(0, len(w) - n + 1); return " ".join(w[a:a + n])
def gold(i):
    p = SEL[i]; b = C.ITEMS[i][2]; html = bytes_to_str(b, detect_encoding(b))
    outs = []
    try: outs.append(extract_plain_text(HTMLTree.parse(html), main_content=True) or "")
    except Exception: outs.append("")
    try: outs.append(trafilatura.extract(html, include_comments=False) or "")
    except Exception: outs.append("")
    try: outs.append(rs_trafilatura.extract(html).main_content or "")
    except BaseException: outs.append("")
    outs.append(AC[i])
    outs.append(elek.extract(b, model=False) or "")
    norm = [N(o) for o in outs]
    sibs = []
    for u, h in SIB.get(i, []):
        try: sibs.append({N(x[1]) for x in elek.features(zlib.decompress(h))})
        except Exception: pass
    own = [(x[1], N(x[1])) for x in elek.features(b)]
    tot = sum(len(n) for t, n in own) or 1
    # a sibling with most of the page's text is the same content under another URL (print, page or query
    # variants): it would mark the content itself as template, so it is not used
    sibs = [s for s in sibs if sum(len(n) for t, n in own if n in s) / tot < 0.7]
    need = min(2, len(sibs))
    blocks = []
    for t, n in own:
        if len(n) < 2: continue
        tmpl = need > 0 and sum(n in s for s in sibs) >= need
        votes = sum(n in o for o in norm)
        blocks.append((t, n, tmpl, votes))
    seen, content = set(), []
    for t, n, tmpl, v in blocks:
        if not tmpl and v >= 3 and n not in seen: content.append((t, v)); seen.add(n)
    main = "\n\n".join(t for t, v in content)
    if sum(c.isalpha() for c in main) < 50: return None
    rnd = random.Random(i); nm = N(main)
    w = []
    for t, v in sorted(content, key=lambda x: (-x[1], -len(x[0]))):
        s = snippet(t, rnd)
        if s and s not in w: w.append(s)
        if len(w) >= 5: break
    wo = []
    for t, n, tmpl, v in sorted(blocks, key=lambda x: -len(x[0])):
        if not tmpl: continue
        s = snippet(t, rnd)
        if s and N(s) not in nm and s not in wo: wo.append(s)
        if len(wo) >= 5: break
    allc = sum(len(t) for t, v in content)
    return {"url": p["url"], "language": p["top"] if p["zxx_page"] else p["lang"], "glotlid_top": p["top"],
            "schema_types": p["types"], "siblings": len(sibs),
            "main_content": main, "with": w, "without": wo,
            "agreement_5of5": round(sum(len(t) for t, v in content if v == 5) / max(allc, 1), 3)}
if __name__ == "__main__":
    by = collections.defaultdict(list)
    for i, p in enumerate(SEL): by[p["warc"]].append((p["rec"], i))
    C.ITEMS = [None] * len(SEL)
    for w, lst in by.items():
        recs = C.records(os.path.join(WD, w)); 
        for k, i in lst: C.ITEMS[i] = recs[k]
    AC = [a for a, t in C.atlantic_all(len(SEL), 90)]
    with Pool(90) as pool: G = pool.map(gold, range(len(SEL)), chunksize=8)
    kept = collections.Counter()
    for i, g in enumerate(G):
        if g is None: continue
        split = "test" if int(hashlib.md5(SEL[i]["host"].encode()).hexdigest(), 16) % 10 < 3 else "dev"
        fid = "%05d" % i
        for d in ("html", "ground-truth"): os.makedirs(os.path.join(OUT, split, d), exist_ok=True)
        open(os.path.join(OUT, split, "html", fid + ".html"), "wb").write(C.ITEMS[i][2])
        g["file_id"] = fid
        json.dump(g, open(os.path.join(OUT, split, "ground-truth", fid + ".json"), "w"), ensure_ascii=False, indent=1)
        kept[split] += 1
    print("kept", dict(kept), "dropped", sum(g is None for g in G))
