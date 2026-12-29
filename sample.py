"""Index every HTML page of the benchmark WARCs: URL, host, page language (GlotLID v4), platform, page type hints.
Usage: sample.py WARC_DIR GLOTLID_MODEL OUT.pkl"""
import sys, glob, re, pickle, fasttext
from urllib.parse import urlsplit
from multiprocessing import Pool
import os
sys.path.insert(0, os.path.join(os.environ.get("ELEK_REPO", "../elek"), "bench")); import cc_compare as C  # elek checkout
import elek
from resiliparse.extract.html2text import extract_plain_text
from resiliparse.parse.encoding import bytes_to_str, detect_encoding
from resiliparse.parse.html import HTMLTree
WARCS = sorted(glob.glob(sys.argv[1] + "/*.warc.gz"))
TYPE = re.compile(rb'"@type"\s*:\s*"([A-Za-z]{3,40})"|property=["\']og:type["\'][^>]*content=["\']([a-z.]{3,30})', re.I)
def work(arg):
    w, k, url, b = arg
    try:
        e = elek.extract(b, model=False) or ""
        rs = extract_plain_text(HTMLTree.parse(bytes_to_str(b, detect_encoding(b))), main_content=True) or ""
    except Exception:
        e, rs = "", ""
    types = sorted({(m.group(1) or m.group(2)).decode("latin1").lower() for m in TYPE.finditer(b[:300000])})[:8]
    return w, k, url, (e + "\n" + rs)[:6000].replace("\n", " "), len(e), len(rs), len(b), types
def items():
    for w, p in enumerate(WARCS):
        for k, (rid, url, b) in enumerate(C.records(p)):
            yield w, k, url, b
if __name__ == "__main__":
    rows = []
    with Pool(90) as pool:
        for x in pool.imap(work, items(), chunksize=32):
            rows.append(x)
            if len(rows) % 20000 == 0: print(len(rows), flush=True)
    m = fasttext.load_model(sys.argv[2])
    labs, probs = m.predict([x[3] for x in rows], k=5)
    out = []
    for x, ls, ps in zip(rows, labs, probs):
        ls = [l[9:] for l in ls]
        nat = [(l, p) for l, p in zip(ls, ps) if not l.startswith("zxx_")]
        out.append({"warc": WARCS[x[0]].split("/")[-1], "rec": x[1], "url": x[2], "host": urlsplit(x[2]).hostname,
                    "lang": nat[0][0] if nat else None, "lang_p": float(nat[0][1]) if nat else 0.0,
                    "top": ls[0], "zxx_page": ls[0].startswith("zxx_"), "elek_chars": x[4], "resil_chars": x[5],
                    "html_bytes": x[6], "types": x[7]})
    pickle.dump(out, open(sys.argv[3], "wb")); print("DONE", len(out))
