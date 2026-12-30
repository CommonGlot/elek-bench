"""Where elek differs from the Claude gold: missed and extra characters by block kind, per group, plus examples.
Usage: llm_diag.py GOLD_DIR LABEL_DIR PAGES.jsonl PRED_DIR [GROUP ...]"""
import sys, json, glob, os, re, collections
import elek
GOLD, LD, PJ, PRED = sys.argv[1:5]; WANT = set(sys.argv[5:])
N = lambda s: re.sub(r"\s+", " ", s).strip().lower()
P = {json.loads(l)["file_id"]: json.loads(l) for l in open(PJ, encoding="utf-8")}
miss, extra, ex_m, ex_e = collections.Counter(), collections.Counter(), collections.defaultdict(list), collections.defaultdict(list)
tot = collections.Counter()
for gf in glob.glob(os.path.join(GOLD, "*", "ground-truth", "*.json")):
    g = json.load(open(gf, encoding="utf-8")); fid = g["file_id"]; lang = g["language"]
    if WANT and lang not in WANT and lang.split("_")[-1] not in WANT: continue
    if not g["main_content"].strip(): continue
    lab = set(json.load(open(os.path.join(LD, fid + ".json")))["main_ids"])
    out = N(open(os.path.join(PRED, fid + ".txt"), encoding="utf-8").read())
    html = open(os.path.join(os.path.dirname(os.path.dirname(gf)), "html", fid + ".html"), "rb").read()
    feats = [x for x in elek.features(html) if len(re.sub(r"[\s#*>|`_\-]+", " ", x[1]).strip()) >= 2]
    for i, x in enumerate(feats):
        t = x[1]; n = N(t); good = x[2]; inout = n in out
        size = "short<40" if len(n) < 40 else ("mid<200" if len(n) < 200 else "long")
        kind = ("rule-keep" if good else "rule-drop") + " " + size
        if i in lab:
            tot[lang] += len(n)
            if not inout: miss[kind] += len(n); ex_m[kind].append((len(n), lang, g["url"][:60], t[:140].replace("\n", " ")))
        elif inout:
            extra[kind] += len(n); ex_e[kind].append((len(n), lang, g["url"][:60], t[:140].replace("\n", " ")))
print("gold chars", sum(tot.values()))
for name, c in (("MISSED (Claude keeps, elek drops)", miss), ("EXTRA (elek keeps, Claude drops)", extra)):
    print("==", name, "total", sum(c.values()))
    for k, v in c.most_common(): print("  %-22s %8d" % (k, v))
import random
rnd = random.Random(1)
for name, d in (("MISSED", ex_m), ("EXTRA", ex_e)):
    for k in sorted(d, key=lambda k: -sum(x[0] for x in d[k]))[:4]:
        print("== examples", name, k)
        for x in rnd.sample(d[k], min(8, len(d[k]))): print("  ", x)
