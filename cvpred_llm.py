"""Write cross-validated outputs of the stacked model (400 trees, 127 leaves, WCXB weight 0.5, rule (0.25, 0.5)) per page.
Usage: cvpred_llm.py OUT_PREFIX EV_DIR PRED_DIR WCXB_DIR OUT_DIR"""
import sys, os, numpy as np
OUTD = sys.argv.pop()
sys.argv = sys.argv[:5]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stack_llm.py")).read().replace("S.run(", "#S.run(")
exec(compile(src, "stack_llm", "exec"))
os.makedirs(OUTD, exist_ok=True)
for f in range(5):
    m = S.train([b for b in S.B if b["fold"] != f], 400, 127, 0.5)
    for b in S.B:
        if b["fold"] == f:
            t = S.text(b, S.decide((0.25, 0.5), b["G"], m.predict(b["X"]))) if len(b["X"]) else ""
            open(os.path.join(OUTD, b["fid"] + ".txt"), "w", encoding="utf-8").write(t)
print("written")
