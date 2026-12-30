"""Write one tool's output for every page of a gold folder. Usage: llm_pred.py TOOL GOLD_DIR OUT_DIR
TOOL: resiliparse | trafilatura | trafilatura-default | rs-trafilatura | atlantic-cc | elek | elek-rules (elek = installed build)"""
import sys, os, glob
from multiprocessing import Pool
TOOL, GOLD, OUT = sys.argv[1:4]
def run(path):
    b = open(path, "rb").read()
    try:
        if TOOL == "resiliparse":
            from resiliparse.extract.html2text import extract_plain_text
            from resiliparse.parse.encoding import bytes_to_str, detect_encoding
            from resiliparse.parse.html import HTMLTree
            return path, extract_plain_text(HTMLTree.parse(bytes_to_str(b, detect_encoding(b))), main_content=True) or ""
        if TOOL.startswith("trafilatura"):
            import trafilatura
            from resiliparse.parse.encoding import bytes_to_str, detect_encoding
            h = bytes_to_str(b, detect_encoding(b))
            return path, (trafilatura.extract(h) if TOOL == "trafilatura-default" else trafilatura.extract(h, include_comments=False)) or ""
        if TOOL == "rs-trafilatura":
            import rs_trafilatura
            from resiliparse.parse.encoding import bytes_to_str, detect_encoding
            return path, rs_trafilatura.extract(bytes_to_str(b, detect_encoding(b))).main_content or ""
        if TOOL == "atlantic-cc":
            from resiliparse._extract_rs import extract_plain_text
            from resiliparse.parse.encoding import bytes_to_str, detect_encoding
            return path, extract_plain_text(bytes_to_str(b, detect_encoding(b)), main_content=True, preserve_formatting="markdown") or ""
        import elek
        return path, (elek.extract(b, model=False) if TOOL == "elek-rules" else elek.extract(b)) or ""
    except BaseException:
        return path, ""
if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(GOLD, "*", "html", "*.html")))
    pool = Pool(30, maxtasksperchild=50); jobs = [(p, pool.apply_async(run, (p,))) for p in paths]; hung = 0
    for p, j in jobs:
        try: _, t = j.get(timeout=120)
        except Exception: t = ""; hung += 1
        open(os.path.join(OUT, os.path.basename(p)[:-5] + ".txt"), "w", encoding="utf-8").write(t)
    pool.terminate(); print(TOOL, len(paths), "pages, hung", hung)
