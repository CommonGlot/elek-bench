"""Block model trained on Claude block labels (elek-bench subset) + WCXB dev gold. Host-grouped 5-fold CV on the
Claude pages; output simulated as the join of kept blocks; scores per group. Also WCXB dev/test.
Usage: train_llm.py GOLD_DIR LABEL_DIR WCXB_DIR OUT_PREFIX"""
import sys, os, re, json, glob, hashlib, collections, pickle, numpy as np, lightgbm as lgb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import evaluate as E
import elek
GOLD, LD, WX, OUT = sys.argv[1:5]
N = lambda s: re.sub(r"[\s#*>|`_\-]+", " ", s).strip().lower()
def feats(h):
    fs = elek.features(h)
    return np.array([f for f, *_ in fs], np.float32).reshape(-1, 55), [x[1] for x in fs], np.array([x[2] for x in fs], bool)
cache = OUT + ".data.pkl"
if os.path.exists(cache): B, W = pickle.load(open(cache, "rb"))
else:
    B = []
    for gf in sorted(glob.glob(os.path.join(GOLD, "*", "ground-truth", "*.json"))):
        g = json.load(open(gf, encoding="utf-8")); fid = g["file_id"]
        X, T, G = feats(open(os.path.join(os.path.dirname(os.path.dirname(gf)), "html", fid + ".html"), "rb").read())
        ids = set(json.load(open(os.path.join(LD, fid + ".json")))["main_ids"])
        kept = [k for k, t in enumerate(T) if len(N(t)) >= 2]; y = np.zeros(len(T), bool)
        for j, k in enumerate(kept):
            if j in ids: y[k] = True
        host = re.sub(r"^https?://(www\.)?([^/:]+).*", r"\2", g["url"])
        B.append(dict(fid=fid, split=os.path.basename(os.path.dirname(os.path.dirname(gf))), g=g, X=X, T=T, G=G, y=y, fold=int(hashlib.md5(host.encode()).hexdigest(), 16) % 5))
    W = {}
    for split in ("dev", "test"):
        W[split] = []
        for gf in sorted(glob.glob(os.path.join(WX, split, "ground-truth", "*.json"))):
            g = json.load(open(gf, encoding="utf-8")); i = os.path.basename(gf)[:-5]
            X, T, G = feats(open(os.path.join(WX, split, "html", i + ".html"), "rb").read())
            mc = g["ground_truth"].get("main_content") or ""; gold = N(mc)
            W[split].append(dict(g=g, X=X, T=T, G=G, y=np.array([len(N(t)) >= 3 and N(t) in gold for t in T], bool), gold=mc))
    pickle.dump((B, W), open(cache, "wb"))
print("claude pages", len(B), "blocks", sum(len(b["T"]) for b in B), "wcxb dev", len(W["dev"]), flush=True)
def stack(pages, scale=1.0):
    X = np.concatenate([p["X"] for p in pages]); y = np.concatenate([p["y"] for p in pages]).astype(np.float32)
    w = np.log1p(np.concatenate([[len(t) for t in p["T"]] for p in pages])).astype(np.float32) * scale
    return X, y, w
PAR = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 63, "min_data_in_leaf": 50, "feature_fraction": 0.8,
       "bagging_fraction": 0.8, "bagging_freq": 1, "verbose": -1, "num_threads": 30}
def train(cl, wx_w=1.0):
    Xc, yc, wc = stack(cl); Xw, yw, ww = stack(W["dev"])
    ww = ww * (wc.sum() / ww.sum()) * wx_w
    return lgb.train(PAR, lgb.Dataset(np.concatenate([Xc, Xw]), np.concatenate([yc, yw]), weight=np.concatenate([wc, ww])), num_boost_round=400)
def decide(rule, G, p):
    if rule == "rules": return G
    if rule.startswith("o"):   # oAA: drop rule-kept blocks with p < AA/100 (fallbacks as in elek)
        a = int(rule[1:3]) / 100; k = G & (p > a); k = k if k.any() else (G if G.any() else p > 0.7)
        if len(rule) > 3: k = k | (~G & (p > int(rule[4:]) / 100))  # oAAaBB: also add rule-dropped blocks with p > BB/100
        return k
    t = int(rule[1:]) / 100; k = p > t        # pTT: model alone, threshold TT/100
    return k if k.any() else p >= p.max()
RULES = ["rules", "o20", "o30", "o40", "o20a90", "o30a80", "o30a70", "p40", "p50", "p60"]
def text(p, keep):
    seen, out = set(), []
    for t, k in zip(p["T"], keep):
        n = N(t)
        if k and n and n not in seen: out.append(t); seen.add(n)
    return "\n".join(out)
# cross-validated probabilities on the Claude pages
for f in range(5):
    m = train([b for b in B if b["fold"] != f])
    for b in B:
        if b["fold"] == f: b["p"] = m.predict(b["X"]) if len(b["X"]) else np.zeros(0)
res = {r: [] for r in RULES}
for b in B:
    gold = b["g"]["main_content"]
    if not gold.strip(): continue
    for r in RULES:
        res[r].append((b["g"]["language"], E.f1(text(b, decide(r, b["G"], b["p"])) if len(b["X"]) else "", gold)[2], b["g"].get("second")))
pickle.dump(res, open(OUT + ".cv.pkl", "wb"))
def groups(rows):
    G = collections.defaultdict(list); top = set(E.__dict__.get("TOP", []))
    for l, f, s in rows:
        G["all"].append(f); G["script " + l.split("_")[-1]].append(f); G["lang " + l].append(f)
        G["zxx" if l.startswith("zxx_") else "non-zxx"].append(f)
    return {k: (len(v), float(np.mean(v))) for k, v in G.items()}
for r in RULES:
    g = groups(res[r]); print("CV %-8s all %.4f  zxx %.4f" % (r, g["all"][1], g["zxx"][1]), flush=True)
# model on all Claude pages of the dev split (test pages stay unseen) + WCXB dev; WCXB scores
mf = train([b for b in B if b["split"] == "dev"])
mf.save_model(OUT + ".txt")
for split in ("dev", "test"):
    for r in RULES:
        F = [E.f1(text(p, decide(r, p["G"], mf.predict(p["X"]))) if len(p["X"]) else "", p["gold"])[2] for p in W[split]]
        print("WCXB %s %-8s %.4f" % (split, r, np.mean(F)), flush=True)
