"""Stacking test: add 'the current elek (exp) keeps this block' as a feature. Same CV and group check as sweep_llm.py.
Usage: stack_llm.py OUT_PREFIX EV_DIR PRED_DIR WCXB_DIR"""
import sys, os, re, glob, pickle, collections, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sweep_llm as S
import elek
PRE, EV, PRED, WX = sys.argv[1:5]
N = lambda s: re.sub(r"\s+", " ", s).strip().lower()
def addflag(p, out):
    o = N(out); f = np.array([1.0 if N(t) and N(t) in o else 0.0 for t in p["T"]], np.float32).reshape(-1, 1)
    p["X"] = np.hstack([p["X"][:, :55], f]) if len(p["X"]) else np.zeros((0, 56), np.float32)
for b in S.B: addflag(b, open(os.path.join(PRED, b["fid"] + ".txt"), encoding="utf-8").read())
for split in ("dev", "test"):
    files = sorted(glob.glob(os.path.join(WX, split, "ground-truth", "*.json")))
    for p, gf in zip(S.W[split], files):
        h = open(os.path.join(WX, split, "html", os.path.basename(gf)[:-5] + ".html"), "rb").read()
        addflag(p, elek.extract(h) or "")
print("flag added", flush=True)
S.run([(400, 63, 0.5), (400, 127, 0.5), (800, 63, 0.5)])
