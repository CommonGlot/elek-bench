"""Pick a language-diverse subset of elek-bench for LLM labels and export each page's blocks.
Usage: select_llm.py DATA_DIR SEL.pkl N OUT.jsonl
Quotas: the 30 largest Common Crawl languages 30 pages each (and the remainder to N); every zxx label up to 60 pages, round-robin over the page's best non-zxx
language; every script at least 15 pages; the rest one or two pages per other language. Inside a group pages are
spread over page types (schema.org / og types) and top-level domains."""
import sys, json, pickle, random, re, collections, glob, os
DATA, SELF, N, OUT = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
SEL = pickle.load(open(SELF, "rb"))
P = []
for split in ("dev", "test"):
    for f in glob.glob(os.path.join(DATA, split, "ground-truth", "*.json")):
        g = json.load(open(f, encoding="utf-8")); i = int(g["file_id"])
        g["split"] = split; g["second"] = SEL[i]["lang"]; P.append(g)
rnd = random.Random(7); rnd.shuffle(P)
lab = lambda g: g["language"]
scr = lambda g: lab(g).split("_")[1]
kind = lambda g: (g["schema_types"] or ["none"])[0].lower().split("/")[-1]
tld = lambda g: re.sub(r"^https?://([^/:]+).*", r"\1", g["url"]).split(".")[-1]
def spread(pages, key=kind):
    """Round-robin over page types, then TLDs, so one group is not all one kind of site."""
    by = collections.defaultdict(list)
    for g in pages: by[key(g)].append(g)
    out, seen = [], collections.Counter()
    while any(by.values()):
        for k in list(by):
            if by[k]:
                lst = by[k]; j = min(range(len(lst)), key=lambda x: seen[tld(lst[x])]); g = lst.pop(j); seen[tld(g)] += 1; out.append(g)
    return out
chosen, ids = [], set()
def take(pages, n):
    k = 0
    for g in pages:
        if k >= n: break
        if g["file_id"] not in ids: chosen.append(g); ids.add(g["file_id"]); k += 1
cnt = collections.Counter(lab(g) for g in P if not lab(g).startswith("zxx_"))
# the 30 largest Common Crawl languages (GlotLID labels), not our capped counts
TOP = ("eng_Latn rus_Cyrl cmn_Hani deu_Latn jpn_Jpan spa_Latn fra_Latn ita_Latn por_Latn pol_Latn nld_Latn tur_Latn "
       "fas_Arab vie_Latn ind_Latn kor_Hang ukr_Cyrl arb_Arab ces_Latn swe_Latn hun_Latn ron_Latn ell_Grek dan_Latn "
       "fin_Latn heb_Hebr tha_Thai hin_Deva nob_Latn slk_Latn").split()
top = [l for l in TOP if cnt[l]]
for l in top: take(spread([g for g in P if lab(g) == l]), 30)
for z in sorted({lab(g) for g in P if lab(g).startswith("zxx_")}):
    pages = [g for g in P if lab(g) == z]
    take(spread(pages, key=lambda g: g["second"]), 60)
have = collections.Counter(scr(g) for g in chosen)
for s in sorted({scr(g) for g in P if not lab(g).startswith("zxx_")}):
    if have[s] < 15:
        pages = [g for g in P if scr(g) == s and not lab(g).startswith("zxx_")]
        take(spread(pages, key=lab), 15 - have[s])
others = [l for l in cnt if l not in top]
for rnd_i in range(2):
    for l in sorted(others, key=lambda l: cnt[l]):
        if len(chosen) >= N: break
        take(spread([g for g in P if lab(g) == l]), 1)
k = 0
while len(chosen) < N and k < 200:
    for l in top:
        if len(chosen) >= N: break
        take(spread([g for g in P if lab(g) == l]), 1)
    k += 1
def title(fid, split):
    h = open(os.path.join(DATA, split, "html", fid + ".html"), "rb").read(200000).decode("utf-8", "replace")
    m = re.search(r"<title[^>]*>(.*?)</title>", h, re.S | re.I); return re.sub(r"\s+", " ", m.group(1)).strip()[:300] if m else ""
with open(OUT, "w", encoding="utf-8") as f:
    for g in chosen[:N]:
        f.write(json.dumps({"file_id": g["file_id"], "split": g["split"], "url": g["url"], "language": lab(g), "second": g["second"],
                            "title": title(g["file_id"], g["split"]), "blocks": [b[0] for b in g["_internal"]["blocks"]]}, ensure_ascii=False) + "\n")
C = collections.Counter
ch = chosen[:N]
print("pages", len(ch), "labels", len(C(lab(g) for g in ch)), "scripts", len(C(scr(g) for g in ch)), "split", C(g["split"] for g in ch))
print("zxx", {z: (n, len({g["second"] for g in ch if lab(g) == z})) for z, n in C(lab(g) for g in ch if lab(g).startswith("zxx_")).items()})
print("scripts", dict(C(scr(g) for g in ch).most_common()))
print("types", dict(C(kind(g) for g in ch).most_common(12)))
