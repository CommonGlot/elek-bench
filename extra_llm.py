"""Add Claude-labelled training pages (select_train.py + llm_label.py) to the stacked block model; same CV and group
check as stack_llm.py, the extra pages are in every training fold (their hosts are not in the benchmark).
Usage: extra_llm.py OUT_PREFIX EV_DIR PRED_DIR WCXB_DIR TRAIN_DIR LABEL_DIR EXP_PRED_DIR"""
import sys, os, re, glob, json, pickle, numpy as np
TD, LD, XP = sys.argv[5:8]; sys.argv = sys.argv[:5]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stack_llm.py")).read().replace("S.run(", "#S.run(")
exec(compile(src, "stack_llm", "exec"))
import elek
N2 = lambda s: re.sub(r"[\s#*>|`_\-]+", " ", s).strip().lower()
cache = os.path.join(TD, "extra.pkl")
if os.path.exists(cache): T2 = pickle.load(open(cache, "rb"))
else:
    T2 = []
    for lf in sorted(glob.glob(os.path.join(LD, "*.json"))):
        fid = os.path.basename(lf)[:-5]; r = json.load(open(lf))
        if r.get("main_ids") is None: continue
        fs = elek.features(open(os.path.join(TD, "html", fid + ".html"), "rb").read())
        X = np.array([f for f, *_ in fs], np.float32).reshape(-1, 55); T = [x[1] for x in fs]
        if not len(T): continue
        ids = set(r["main_ids"]); kept = [k for k, t in enumerate(T) if len(N2(t)) >= 2]; y = np.zeros(len(T), bool)
        for j, k in enumerate(kept):
            if j in ids: y[k] = True
        p = dict(fid=fid, X=X, T=T, y=y); addflag(p, open(os.path.join(XP, fid + ".txt"), encoding="utf-8").read()); T2.append(p)
    pickle.dump(T2, open(cache, "wb"))
print("extra pages", len(T2), "blocks", sum(len(p["T"]) for p in T2), "main share %.3f" % np.mean(np.concatenate([p["y"] for p in T2])), flush=True)
base_stack, base_train = S.stack, S.train
def stack(pages):
    X, y, w = base_stack(pages)
    s = np.concatenate([np.full(len(p["T"]), p.get("ws", 1.0), np.float32) for p in pages]); return X, y, w * s
S.stack = stack
WS = float(os.environ.get("WS", "1.0"))
for p in T2: p["ws"] = WS
S.train = lambda cl, *a: base_train(list(cl) + T2, *a)
print("extra weight", WS, flush=True)
S.run([(400, 127, 0.5), (800, 127, 0.5), (800, 255, 0.5)])
