"""Choose language-diverse Common Crawl pages for elek-bench.

Usage: python pages.py index WARC_DIR GLOTLID_MODEL INDEX.pkl
       python pages.py select INDEX.pkl WARC_DIR N OUT_DIR [--exclude PAGES.jsonl ...] [--test 0.3]

index: every HTML response of the WARC files (status 200), with URL, GlotLID v4 label of the text of elek and
Resiliparse (the best label and the best non-zxx label), sizes and schema.org / og page types.
select: one page per host, hosts of --exclude files left out. Quotas: the 30 largest Common Crawl languages
--top pages each; every zxx label up to --zxx pages, round-robin over the page's best non-zxx label; every script
at least --script pages; other languages up to --small each; the rest to the top languages. Inside a group pages
are spread over page types and top-level domains. --test puts that share of the hosts in the test split.
Writes OUT_DIR/pages.jsonl (page, title and elek's text blocks, as label.py reads them) and OUT_DIR/html/<file_id>.html."""
import argparse, collections, glob, hashlib, json, os, pickle, random, re, sys
from multiprocessing import Pool
from urllib.parse import urlsplit

TOP = ("eng_Latn rus_Cyrl cmn_Hani deu_Latn jpn_Jpan spa_Latn fra_Latn ita_Latn por_Latn pol_Latn nld_Latn tur_Latn "
       "fas_Arab vie_Latn ind_Latn kor_Hang ukr_Cyrl arb_Arab ces_Latn swe_Latn hun_Latn ron_Latn ell_Grek dan_Latn "
       "fin_Latn heb_Hebr tha_Thai hin_Deva nob_Latn slk_Latn").split()
TYPE = re.compile(rb'"@type"\s*:\s*"([A-Za-z]{3,40})"|property=["\']og:type["\'][^>]*content=["\']([a-z.]{3,30})', re.I)
N = lambda s: re.sub(r"[\s#*>|`_\-]+", " ", s).strip().lower()
host = lambda u: re.sub(r"^https?://(www\.)?([^/:]+).*", r"\2", u).lower()


def records(path):
    """HTML responses of a WARC file as (record id, URL, body); records with a broken HTTP header are skipped."""
    from fastwarc.warc import ArchiveIterator, WarcRecordType
    out = []
    for r in ArchiveIterator(open(path, "rb"), record_types=WarcRecordType.response, parse_http=False):
        try:
            r.parse_http()
        except Exception:
            continue
        if r.http_headers is None or r.http_headers.status_code != 200 or "html" not in (r.http_content_type or "").lower():
            continue
        b = r.reader.read()
        if b:
            out.append((r.record_id.strip("<>"), r.headers.get("WARC-Target-URI", ""), b))
    return out


def _page(arg):
    import elek
    from resiliparse.extract.html2text import extract_plain_text
    from resiliparse.parse.encoding import bytes_to_str, detect_encoding
    from resiliparse.parse.html import HTMLTree
    w, k, url, b = arg
    try:
        e = elek.extract(b, model=False) or ""
        rs = extract_plain_text(HTMLTree.parse(bytes_to_str(b, detect_encoding(b))), main_content=True) or ""
    except Exception:
        e, rs = "", ""
    types = sorted({(m.group(1) or m.group(2)).decode("latin1").lower() for m in TYPE.finditer(b[:300000])})[:8]
    return w, k, url, (e + "\n" + rs)[:6000].replace("\n", " "), len(e), len(rs), len(b), types


def index(a):
    import fasttext
    warcs = sorted(glob.glob(os.path.join(a.warc_dir, "*.warc.gz")))
    items = ((w, k, url, b) for w, p in enumerate(warcs) for k, (rid, url, b) in enumerate(records(p)))
    with Pool(a.workers) as pool:
        rows = list(pool.imap(_page, items, chunksize=32))
    labs, probs = fasttext.load_model(a.glotlid).predict([x[3] for x in rows], k=5)
    out = []
    for x, ls, ps in zip(rows, labs, probs):
        ls = [l[9:] for l in ls]
        nat = [(l, p) for l, p in zip(ls, ps) if not l.startswith("zxx_")]
        out.append({"warc": os.path.basename(warcs[x[0]]), "rec": x[1], "url": x[2], "host": urlsplit(x[2]).hostname,
                    "lang": nat[0][0] if nat else None, "lang_p": float(nat[0][1]) if nat else 0.0, "top": ls[0],
                    "zxx_page": ls[0].startswith("zxx_"), "elek_chars": x[4], "resil_chars": x[5], "html_bytes": x[6], "types": x[7]})
    pickle.dump(out, open(a.out, "wb"))
    print("pages", len(out))


def select(a):
    import elek
    excl = {host(json.loads(l)["url"]) for f in a.exclude for l in open(f, encoding="utf-8")}
    rnd = random.Random(a.seed)
    I = [p for p in pickle.load(open(a.index, "rb")) if p["lang"] and max(p["elek_chars"], p["resil_chars"]) >= 200 and p["html_bytes"] < 3_000_000]
    rnd.shuffle(I)
    seen_h, P = set(), []
    for p in I:
        h = host(p["url"])
        if h in excl or h in seen_h:
            continue
        seen_h.add(h); p["group"] = p["top"] if p["zxx_page"] else p["lang"]; P.append(p)
    lab = lambda p: p["group"]
    scr = lambda p: lab(p).split("_")[1]
    kind = lambda p: (p["types"] or ["none"])[0].split("/")[-1]
    tld = lambda p: host(p["url"]).split(".")[-1]
    by = collections.defaultdict(list)
    for p in P:
        by[lab(p)].append(p)

    def spread(pages, key=kind):
        """Round-robin over page types (or `key`), then TLDs, so one group is not all one kind of site."""
        g = collections.defaultdict(list)
        for p in pages[:2000]:
            g[key(p)].append(p)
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
            if k >= n or len(chosen) >= a.n:
                break
            if id(p) not in ids:
                chosen.append(p); ids.add(id(p)); k += 1

    order = {l: spread(v) for l, v in by.items()}
    for l in TOP:
        take(order.get(l, []), a.top)
    for z in sorted(l for l in by if l.startswith("zxx_")):
        take(spread(by[z], key=lambda p: p["lang"]), a.zxx)
    have = collections.Counter(scr(p) for p in chosen)
    for s in sorted({scr(p) for p in P if not lab(p).startswith("zxx_")}):
        if have[s] < a.script:
            take(spread([p for p in P if scr(p) == s and not lab(p).startswith("zxx_")], key=lab), a.script - have[s])
    for l in sorted((l for l in by if l not in TOP and not l.startswith("zxx_")), key=lambda l: len(by[l])):
        take(order[l], a.small)
    k = 0
    while len(chosen) < a.n and k < 500:
        for l in TOP:
            take(order.get(l, []), 1)
        k += 1
    os.makedirs(os.path.join(a.out_dir, "html"), exist_ok=True)
    need = collections.defaultdict(list)
    for i, p in enumerate(chosen):
        p["file_id"] = a.prefix + "%05d" % i; need[p["warc"]].append(p)
        test = int(hashlib.md5(host(p["url"]).encode()).hexdigest(), 16) % 1000 < a.test * 1000
        p["split"] = "test" if test else ("dev" if a.test else "train")
    with open(os.path.join(a.out_dir, "pages.jsonl"), "w", encoding="utf-8") as f:
        for w, lst in need.items():
            recs = records(os.path.join(a.warc_dir, w))
            for p in lst:
                b = recs[p["rec"]][2]
                open(os.path.join(a.out_dir, "html", p["file_id"] + ".html"), "wb").write(b)
                h = b[:200000].decode("utf-8", "replace"); m = re.search(r"<title[^>]*>(.*?)</title>", h, re.S | re.I)
                blocks = [x[1] for x in elek.features(b) if len(N(x[1])) >= 2]
                f.write(json.dumps({"file_id": p["file_id"], "split": p["split"], "url": p["url"], "language": lab(p), "second": p["lang"],
                                    "title": re.sub(r"\s+", " ", m.group(1)).strip()[:300] if m else "", "blocks": blocks}, ensure_ascii=False) + "\n")
    C = collections.Counter
    print("pages", len(chosen), "labels", len(C(map(lab, chosen))), "split", dict(C(p["split"] for p in chosen)))
    print("scripts", dict(C(map(scr, chosen)).most_common()))
    print("types", dict(C(map(kind, chosen)).most_common(10)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("index"); s.add_argument("warc_dir"); s.add_argument("glotlid"); s.add_argument("out")
    s.add_argument("--workers", type=int, default=os.cpu_count())
    s = sub.add_parser("select"); s.add_argument("index"); s.add_argument("warc_dir"); s.add_argument("n", type=int); s.add_argument("out_dir")
    s.add_argument("--exclude", nargs="*", default=[], help="pages.jsonl files whose hosts are left out")
    s.add_argument("--top", type=int, default=60); s.add_argument("--zxx", type=int, default=150)
    s.add_argument("--script", type=int, default=40); s.add_argument("--small", type=int, default=8)
    s.add_argument("--test", type=float, default=0.0, help="share of hosts in the test split (the rest: dev); 0 = all train")
    s.add_argument("--prefix", default="t", help="file_id prefix"); s.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    index(a) if a.cmd == "index" else select(a)
