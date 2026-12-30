"""Score a main-content extractor on elek-bench: word F1 against Claude's main content, per page, language,
script and zxx label. Tokens are Unicode words; scripts written without spaces (Chinese, Japanese, Thai, Lao,
Khmer, Myanmar) count one token per character. Pages without main content are skipped unless --keep-empty.

Usage: python evaluate.py --extractor elek                     (test split, data downloaded from Hugging Face)
       python evaluate.py --pred my_outputs/ --split dev,test  (my_outputs/<file_id>.txt per page)
       python evaluate.py --extractor trafilatura --save out/  (also write each output)
Extractors: elek, elek-rules, resiliparse, trafilatura (include_comments=False), trafilatura-default,
rs-trafilatura, atlantic-cc. --data DIR reads DIR/<split>.parquet instead of downloading."""
import argparse, collections, os, re, urllib.request
from multiprocessing import Pool
import pyarrow.parquet as pq

HF = "https://huggingface.co/datasets/CommonGlot/elek-bench/resolve/main/data/%s.parquet"
NOSP = "\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff"
TOK = re.compile("[%s]|[^\\W%s]+" % (NOSP, NOSP))
TOP = ("eng_Latn rus_Cyrl cmn_Hani deu_Latn jpn_Jpan spa_Latn fra_Latn ita_Latn por_Latn pol_Latn nld_Latn tur_Latn "
       "fas_Arab vie_Latn ind_Latn kor_Hang ukr_Cyrl arb_Arab ces_Latn swe_Latn hun_Latn ron_Latn ell_Grek dan_Latn "
       "fin_Latn heb_Hebr tha_Thai hin_Deva nob_Latn slk_Latn").split()   # the 30 largest Common Crawl languages


def tokens(t):
    return TOK.findall(t.lower())


def f1(pred, gold):
    p, g = collections.Counter(tokens(pred)), collections.Counter(tokens(gold))
    if not p or not g:
        return (1.0, 1.0, 1.0) if not p and not g else (0.0, 0.0, 0.0)
    o = sum((p & g).values())
    pr, rc = o / sum(p.values()), o / sum(g.values())
    return pr, rc, (2 * pr * rc / (pr + rc) if o else 0.0)


def load(split, data=None):
    if data:
        return pq.read_table(os.path.join(data, split + ".parquet")).to_pylist()
    cache = os.path.join(os.path.expanduser("~"), ".cache", "elek-bench")
    f = os.path.join(cache, split + ".parquet")
    if not os.path.exists(f):
        os.makedirs(cache, exist_ok=True)
        urllib.request.urlretrieve(HF % split, f + ".part"); os.replace(f + ".part", f)
    return pq.read_table(f).to_pylist()


def extract(name, b):
    if name in ("elek", "elek-rules"):
        import elek
        return elek.extract(b, model=name == "elek") or ""
    from resiliparse.parse.encoding import bytes_to_str, detect_encoding
    h = bytes_to_str(b, detect_encoding(b))
    if name == "resiliparse":
        from resiliparse.extract.html2text import extract_plain_text
        from resiliparse.parse.html import HTMLTree
        return extract_plain_text(HTMLTree.parse(h), main_content=True) or ""
    if name == "trafilatura":
        import trafilatura
        return trafilatura.extract(h, include_comments=False) or ""
    if name == "trafilatura-default":
        import trafilatura
        return trafilatura.extract(h) or ""
    if name == "rs-trafilatura":
        import rs_trafilatura
        return rs_trafilatura.extract(h).main_content or ""
    if name == "atlantic-cc":
        from resiliparse._extract_rs import extract_plain_text
        return extract_plain_text(h, main_content=True, preserve_formatting="markdown") or ""
    raise SystemExit("unknown extractor " + name)


def _run(arg):
    try:
        return extract(*arg)
    except Exception:
        return ""


def outputs(name, pages, workers, timeout=120):
    """One output per page; a page that fails or takes longer than `timeout` seconds counts as empty."""
    pool = Pool(workers, maxtasksperchild=50)
    jobs = [pool.apply_async(_run, ((name, p["html"]),)) for p in pages]
    out = []
    for j in jobs:
        try:
            out.append(j.get(timeout=timeout))
        except Exception:
            out.append("")
    pool.terminate()
    return out


def report(rows):
    groups = collections.defaultdict(list)
    for l, second, p, r, f in rows:
        groups["all"].append((p, r, f))
        groups["zxx (code, data)" if l.startswith("zxx_") else ("top 30 languages" if l in TOP else "other languages")].append((p, r, f))
        groups["script " + l.split("_")[-1]].append((p, r, f))
        if l.startswith("zxx_") and second:
            groups["zxx, second language in " + second.split("_")[-1]].append((p, r, f))
            groups["zxx, second language " + ("eng_Latn" if second == "eng_Latn" else "not English")].append((p, r, f))
        groups["lang " + l].append((p, r, f))
    mean = lambda v: sum(v) / len(v)
    print("| group | pages | F1 | P | R |\n|---|---|---|---|---|")
    for k in sorted(groups, key=lambda k: (k != "all", k.startswith("lang "), k.startswith("script "), k.startswith("zxx,"), -len(groups[k]))):
        v = groups[k]
        print("| %s | %d | %.3f | %.3f | %.3f |" % (k, len(v), mean([x[2] for x in v]), mean([x[0] for x in v]), mean([x[1] for x in v])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", help="split, or several: dev,test")
    ap.add_argument("--data", help="folder with <split>.parquet (default: download from Hugging Face)")
    ap.add_argument("--extractor")
    ap.add_argument("--pred", help="folder of outputs, <file_id>.txt per page")
    ap.add_argument("--save", help="write each extractor output to SAVE/<file_id>.txt")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--keep-empty", action="store_true", help="also score pages without main content")
    a = ap.parse_args()
    if not (a.extractor or a.pred):
        ap.error("give --extractor or --pred")
    pages = [p for s in a.split.split(",") for p in load(s, a.data) if a.keep_empty or p["main_content"].strip()]
    if a.pred:
        outs = [open(os.path.join(a.pred, p["file_id"] + ".txt"), encoding="utf-8").read()
                if os.path.exists(os.path.join(a.pred, p["file_id"] + ".txt")) else "" for p in pages]
    else:
        outs = outputs(a.extractor, pages, a.workers)
    if a.save:
        os.makedirs(a.save, exist_ok=True)
        for p, o in zip(pages, outs):
            open(os.path.join(a.save, p["file_id"] + ".txt"), "w", encoding="utf-8").write(o)
    report([(p["language"], p["second"], *f1(o, p["main_content"])) for p, o in zip(pages, outs)])


if __name__ == "__main__":
    main()
