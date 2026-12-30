"""Sweep decision rules and model sizes on cached data from train_llm.py; flag groups behind a rival or below elek-exp.
Usage: sweep_llm.py OUT_PREFIX EV_DIR"""
import sys, os, re, pickle, collections, numpy as np, lightgbm as lgb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import evaluate as E
PRE, EV = sys.argv[1:3]
STACK = os.environ.get("STACK")
B, W = pickle.load(open(PRE + ".data.pkl", "rb"))
N = lambda s: re.sub(r"[\s#*>|`_\-]+", " ", s).strip().lower()
def stack(pages):
    return (np.concatenate([p["X"] for p in pages]), np.concatenate([p["y"] for p in pages]).astype(np.float32),
            np.log1p(np.concatenate([[len(t) for t in p["T"]] for p in pages])).astype(np.float32))
def train(cl, rounds, leaves, wx=1.0):
    Xc, yc, wc = stack(cl); Xw, yw, ww = stack(W["dev"]); ww = ww * (wc.sum() / ww.sum()) * wx
    P = {"objective": "binary", "learning_rate": 0.05, "num_leaves": leaves, "min_data_in_leaf": 50, "feature_fraction": 0.8,
         "bagging_fraction": 0.8, "bagging_freq": 1, "verbose": -1, "num_threads": 30}
    return lgb.train(P, lgb.Dataset(np.concatenate([Xc, Xw]), np.concatenate([yc, yw]), weight=np.concatenate([wc, ww])), num_boost_round=rounds)
def decide(r, G, p):
    a, b = r   # keep rule-kept blocks with p > a, rule-dropped blocks with p > b
    k = (G & (p > a)) | (~G & (p > b))
    return k if k.any() else p >= p.max()
def text(p, keep):
    seen, out = set(), []
    for t, k in zip(p["T"], keep):
        n = N(t)
        if k and n and n not in seen: out.append(t); seen.add(n)
    return "\n".join(out)
def rd(f):
    d = {}
    for l in open(f):
        c = [x.strip() for x in l.split("|")[1:-1]]
        if len(c) == 7 and c[1].isdigit(): d[c[0]] = float(c[2])
    return d
RIV = {t: rd(os.path.join(EV, "dev+test_%s.md" % t)) for t in ("resiliparse", "trafilatura", "rs-trafilatura", "atlantic-cc")}
EXP = rd(os.path.join(EV, "dev+test_elek-exp.md"))
RULES = [(0.4, 0.4), (0.3, 0.5), (0.25, 0.5), (0.2, 0.5), (0.3, 0.4)]
def run(CFGS):
    for cfg in CFGS:
        for f in range(5):
            m = train([b for b in B if b["fold"] != f], *cfg)
            for b in B:
                if b["fold"] == f: b["p"] = m.predict(b["X"]) if len(b["X"]) else np.zeros(0)
        mf = train([b for b in B if b["split"] == "dev"], *cfg)
        for r in RULES:
            G = collections.defaultdict(list)
            for b in B:
                gold = b["g"]["main_content"]
                if not gold.strip(): continue
                f1 = E.f1(text(b, decide(r, b["G"], b["p"])) if len(b["X"]) else "", gold)[2]
                l = b["g"]["language"]; s = b["g"].get("second")
                G["all"].append(f1); G["script " + l.split("_")[-1]].append(f1); G["lang " + l].append(f1)
                if l.startswith("zxx_") and s: G["zxx, second language in " + s.split("_")[-1]].append(f1)
            behind, worse = [], []
            for k, v in G.items():
                if len(v) < 10: continue
                f1 = np.mean(v); best = max((RIV[t].get(k, 0) for t in RIV))
                if best > f1: behind.append("%s %.3f<%.3f" % (k, f1, best))
                if k in EXP and f1 < EXP[k] - 0.005: worse.append("%s %.3f<%.3f" % (k, f1, EXP[k]))
            wt = np.mean([E.f1(text(p, decide(r, p["G"], mf.predict(p["X"]))) if len(p["X"]) else "", p["gold"])[2] for p in W["test"]])
            print("cfg %s rule %s: all %.4f wcxb-test %.4f | behind %d: %s | below exp %d: %s" % (cfg, r, np.mean(G["all"]), wt, len(behind), "; ".join(behind), len(worse), "; ".join(worse)), flush=True)

if __name__ == "__main__":
    run([(400, 63, 1.0), (800, 63, 1.0), (400, 127, 1.0), (400, 63, 0.5), (400, 63, 2.0)])
