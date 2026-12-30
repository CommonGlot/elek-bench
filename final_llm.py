"""Train the shipped second block model: Claude labels of the elek-bench dev split + WCXB dev (weight 0.5),
55 elek features + "the first model keeps the block", LightGBM 400 trees, 127 leaves.
Usage: final_llm.py OUT_PREFIX EV_DIR PRED_DIR WCXB_DIR MODEL.txt"""
import sys, os
OUTM = sys.argv.pop(); sys.argv = sys.argv[:5]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stack_llm.py")).read().replace("S.run(", "#S.run(")
exec(compile(src, "stack_llm", "exec"))
m = S.train([b for b in S.B if b["split"] == "dev"], 400, 127, 0.5); m.save_model(OUTM)
print("pages", sum(b["split"] == "dev" for b in S.B), "saved", OUTM)
