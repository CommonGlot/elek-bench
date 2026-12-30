"""Cross-validated outputs of the final2_llm.py setup (rule (0.25, 0.5)) per page, written to OUT_DIR/<file_id>.txt.
Usage: WS=0.5 cvpred2_llm.py OUT_PREFIX EV_DIR PRED_DIR WCXB_DIR TRAIN_DIR LABEL_DIR EXP_PRED_DIR OUT_DIR"""
import sys, os
OUTD = sys.argv.pop()
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "extra_llm.py")).read().replace("S.run(", "#S.run(")
exec(compile(src, "extra_llm", "exec"))
os.makedirs(OUTD, exist_ok=True)
for f in range(5):
    m = S.train([b for b in S.B if b["fold"] != f], 400, 127, 0.5)
    for b in S.B:
        if b["fold"] == f:
            t = S.text(b, S.decide((0.25, 0.5), b["G"], m.predict(b["X"]))) if len(b["X"]) else ""
            open(os.path.join(OUTD, b["fid"] + ".txt"), "w", encoding="utf-8").write(t)
print("written")
