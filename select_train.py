"""Pick language-diverse training pages from an index (sample.py) and export their blocks for LLM labels.
Usage: select_train.py INDEX.pkl WARC_DIR EXCLUDE_PAGES.jsonl N OUT_DIR
One page per host, hosts of EXCLUDE_PAGES left out. Quotas: the 30 largest Common Crawl languages 60 pages each;
every zxx label up to 150 pages round-robin over the page's best non-zxx language; every script at least 40;
other languages up to 8 each; the rest to the top languages. Inside a group pages are spread over page types and TLDs.
Writes OUT_DIR/pages.jsonl (blocks as llm_label.py reads them) and OUT_DIR/html/<file_id>.html."""
import sys, os, re, json, pickle, random, collections
import elek, warcrec as W
sys.path.insert(0, os.path.join(os.environ.get("ELEK_REPO", "../elek"), "bench")); import cc_compare as C
IDX, WD, EXC, N, OUT = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
TOP = ("eng_Latn rus_Cyrl cmn_Hani deu_Latn jpn_Jpan spa_Latn fra_Latn ita_Latn por_Latn pol_Latn nld_Latn tur_Latn "
       "fas_Arab vie_Latn ind_Latn kor_Hang ukr_Cyrl arb_Arab ces_Latn swe_Latn hun_Latn ron_Latn ell_Grek dan_Latn "
       "fin_Latn heb_Hebr tha_Thai hin_Deva nob_Latn slk_Latn").split()
host = lambda u: re.sub(r"^https?://(www\.)?([^/:]+).*", r"\2", u).lower()
excl = {host(json.loads(l)["url"]) for l in open(EXC, encoding="utf-8")}
rnd = random.Random(11)
I = [p for p in pickle.load(open(IDX, "rb")) if p["lang"] and max(p["elek_chars"], p["resil_chars"]) >= 200 and p["html_bytes"] < 3_000_000]
rnd.shuffle(I)
seen_h, P = set(), []
for p in I:
    h = host(p["url"])
    if h in excl or h in seen_h: continue
    seen_h.add(h); p["group"] = p["top"] if p["zxx_page"] else p["lang"]; P.append(p)
print("candidates", len(P), "labels", len({p["group"] for p in P}), flush=True)
lab = lambda p: p["group"]; scr = lambda p: lab(p).split("_")[1]
kind = lambda p: (p["types"] or ["none"])[0].split("/")[-1]
tld = lambda p: host(p["url"]).split(".")[-1]
by = collections.defaultdict(list)
for p in P: by[lab(p)].append(p)
def spread(pages, key=kind):
    g = collections.defaultdict(list)
    for p in pages[:2000]: g[key(p)].append(p)
    out, seen = [], collections.Counter()
    while any(g.values()):
        for k in list(g):
            if g[k]:
                lst = g[k]; j = min(range(len(lst)), key=lambda x: seen[tld(lst[x])]); q = lst.pop(j); seen[tld(q)] += 1; out.append(q)
    return out
chosen, ids = [], set()
def take(pages, n):
    k = 0
    for p in pages:
        if k >= n or len(chosen) >= N: break
        if id(p) not in ids: chosen.append(p); ids.add(id(p)); k += 1
order = {l: spread(v) for l, v in by.items()}
for l in TOP: take(order.get(l, []), 60)
for z in sorted(l for l in by if l.startswith("zxx_")): take(spread(by[z], key=lambda p: p["lang"]), 150)
have = collections.Counter(scr(p) for p in chosen)
for s in sorted({scr(p) for p in P if not lab(p).startswith("zxx_")}):
    if have[s] < 40: take(spread([p for p in P if scr(p) == s and not lab(p).startswith("zxx_")], key=lab), 40 - have[s])
for l in sorted((l for l in by if l not in TOP and not l.startswith("zxx_")), key=lambda l: len(by[l])): take(order[l], 8)
k = 0
while len(chosen) < N and k < 500:
    for l in TOP: take(order.get(l, []), 1)
    k += 1
os.makedirs(os.path.join(OUT, "html"), exist_ok=True)
need = collections.defaultdict(list)
for i, p in enumerate(chosen): p["file_id"] = "t%05d" % i; need[p["warc"]].append(p)
N2 = lambda s: re.sub(r"[\s#*>|`_\-]+", " ", s).strip().lower()
with open(os.path.join(OUT, "pages.jsonl"), "w", encoding="utf-8") as f:
    for w, lst in need.items():
        recs = W.records(os.path.join(WD, w))
        for p in lst:
            b = recs[p["rec"]][2]
            open(os.path.join(OUT, "html", p["file_id"] + ".html"), "wb").write(b)
            h = b[:200000].decode("utf-8", "replace"); m = re.search(r"<title[^>]*>(.*?)</title>", h, re.S | re.I)
            blocks = [x[1] for x in elek.features(b) if len(N2(x[1])) >= 2]
            f.write(json.dumps({"file_id": p["file_id"], "split": "train", "url": p["url"], "language": lab(p), "second": p["lang"],
                                "title": re.sub(r"\s+", " ", m.group(1)).strip()[:300] if m else "", "blocks": blocks}, ensure_ascii=False) + "\n")
Cn = collections.Counter
print("pages", len(chosen), "labels", len(Cn(map(lab, chosen))), "scripts", dict(Cn(map(scr, chosen)).most_common()))
print("zxx", {z: n for z, n in Cn(lab(p) for p in chosen if lab(p).startswith("zxx_")).items()}, "types", dict(Cn(map(kind, chosen)).most_common(10)))
