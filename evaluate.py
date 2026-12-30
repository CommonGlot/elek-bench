"""Score an extractor on elek-bench: word F1 against main_content, and the share of "with" snippets found and
"without" snippets avoided. Tokens are Unicode words; scripts written without spaces (Chinese, Japanese,
Thai, Lao, Khmer, Myanmar) count one token per character. Results per page, language, script and tier.

Usage: python evaluate.py DATA_DIR --split test --pred PRED_DIR      (PRED_DIR/<file_id>.txt per page; {split} in PRED_DIR is replaced)
   or: python evaluate.py DATA_DIR --split test --extractor elek|resiliparse|trafilatura|rs-trafilatura
--leave-out r|t|s|a|e rebuilds the gold without that voter (content = >= 3 of the other 4), so a tool that was
a voter is not scored against its own votes.
"""
import argparse, collections, json, re, sys
from pathlib import Path

NOSP = re.compile(r"[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]")
TOK = re.compile(r"[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]|[^\W\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]+")


def tokens(t):
    return TOK.findall(t.lower())


def f1(pred, gold):
    p, g = collections.Counter(tokens(pred)), collections.Counter(tokens(gold))
    if not p or not g:
        return (1.0, 1.0, 1.0) if not p and not g else (0.0, 0.0, 0.0)
    o = sum((p & g).values())
    pr, rc = o / sum(p.values()), o / sum(g.values())
    return pr, rc, (2 * pr * rc / (pr + rc) if o else 0.0)


def norm(t):
    return re.sub(r"\s+", " ", t).strip().lower()


def extract(name, html):
    if name == "elek":
        import elek
        return elek.extract(html)
    if name == "resiliparse":
        from resiliparse.extract.html2text import extract_plain_text
        from resiliparse.parse.encoding import bytes_to_str, detect_encoding
        return extract_plain_text(bytes_to_str(html, detect_encoding(html)), main_content=True)
    if name == "rs-trafilatura":
        import rs_trafilatura
        return rs_trafilatura.extract(html).main_content or ""
    if name == "trafilatura":
        import trafilatura
        return trafilatura.extract(html) or ""
    raise SystemExit("unknown extractor " + name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--split", default="test", help="split, or several: dev,test")
    ap.add_argument("--pred")
    ap.add_argument("--extractor")
    ap.add_argument("--leave-out", help="voter letter to drop from the gold: r t s a e")
    ap.add_argument("--llm", help="folder of LLM labels (llm_label.py): score against them, on the labelled pages only")
    ap.add_argument("--skip-empty", action="store_true", help="skip pages whose gold main content is empty")
    ap.add_argument("--top", type=int, default=30, help="languages counted as top languages")
    a = ap.parse_args()
    rows = []
    for root, gf in [(Path(a.data) / s, gf) for s in a.split.split(",") for gf in sorted((Path(a.data) / s / "ground-truth").glob("*.json"))]:
        g = json.load(open(gf, encoding="utf-8"))
        if a.llm:
            lf = Path(a.llm) / (g["file_id"] + ".json")
            if not lf.exists(): continue
            ids, seen, keep = json.load(open(lf, encoding="utf-8"))["main_ids"], set(), []
            for i in ids:
                t = g["_internal"]["blocks"][i][0]; n = norm(t)
                if n not in seen: keep.append(t); seen.add(n)
            g["main_content"] = "\n\n".join(keep)
            if not keep: continue  # the LLM found no main content: not scored
        if a.pred:
            pf = Path(a.pred.replace("{split}", root.name)) / (g["file_id"] + ".txt")
            out = pf.read_text(encoding="utf-8") if pf.exists() else ""
        else:
            out = extract(a.extractor, (root / "html" / (g["file_id"] + ".html")).read_bytes())
        gold = g["main_content"]
        if a.skip_empty and not gold.strip(): continue
        if a.leave_out:
            seen, keep = set(), []
            for t, tmpl, vs in g["_internal"]["blocks"]:
                n = norm(t)
                if not tmpl and len(vs.replace(a.leave_out, "")) >= 3 and n not in seen:
                    keep.append(t); seen.add(n)
            gold = "\n\n".join(keep)
        p, r, f = f1(out, gold)
        no = norm(out)
        w = sum(norm(s) in no for s in g["with"]) / len(g["with"]) if g["with"] else None
        wo = sum(norm(s) not in no for s in g["without"]) / len(g["without"]) if g["without"] else None
        rows.append((g["language"], p, r, f, w, wo, g.get("second")))
    cnt = collections.Counter(l for l, *_ in rows)
    top = {l for l, _ in cnt.most_common(a.top)}
    groups = collections.defaultdict(list)
    for x in rows:
        l = x[0]
        groups["all"].append(x)
        groups["zxx (code, data)" if l.startswith("zxx_") else ("top %d languages" % a.top if l in top else "other languages")].append(x)
        groups["script " + l.split("_")[-1]].append(x)
        if l.startswith("zxx_") and x[6]:
            groups["zxx, second language in " + x[6].split("_")[-1]].append(x)
            groups["zxx, second language " + ("eng_Latn" if x[6] == "eng_Latn" else "not English")].append(x)
        groups["lang " + l].append(x)
    mean = lambda v: sum(v) / len(v) if v else float("nan")
    print("| group | pages | F1 | P | R | with | without |\n|---|---|---|---|---|---|---|")
    order = sorted(groups, key=lambda k: (not k == "all", k.startswith("lang "), k.startswith("script "), k.startswith("zxx,"), -len(groups[k])))
    for k in order:
        v = groups[k]
        print("| %s | %d | %.3f | %.3f | %.3f | %.3f | %.3f |" % (k, len(v), mean([x[3] for x in v]), mean([x[1] for x in v]), mean([x[2] for x in v]),
              mean([x[4] for x in v if x[4] is not None]), mean([x[5] for x in v if x[5] is not None])))


if __name__ == "__main__":
    main()
