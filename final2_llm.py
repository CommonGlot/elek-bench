"""Train the shipped second block model: Claude labels of the elek-bench dev split + the extra training pages
(weight WS, default 0.5) + WCXB dev (weight 0.5); 55 elek features + "the first model keeps the block"; 400 trees, 127 leaves.
Usage: WS=0.5 final2_llm.py OUT_PREFIX EV_DIR PRED_DIR WCXB_DIR TRAIN_DIR LABEL_DIR EXP_PRED_DIR MODEL.txt"""
import sys, os
OUTM = sys.argv.pop()
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "extra_llm.py")).read().replace("S.run(", "#S.run(")
exec(compile(src, "extra_llm", "exec"))
m = S.train([b for b in S.B if b["split"] == "dev"], 400, 127, 0.5); m.save_model(OUTM)
print("saved", OUTM)
