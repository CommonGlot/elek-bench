"""Write the Claude-labelled pages as parquet (one file per split): train (select_train.py pages), dev and test (Claude gold).
Usage: hf_export.py LLM_PAGES.jsonl LLM_LABELS GOLD_DIR TRAIN_PAGES.jsonl TRAIN_LABELS TRAIN_HTML OUT_DIR"""
import sys, os, json, re, pyarrow as pa, pyarrow.parquet as pq
LP, LL, GD, TP, TL, TH, OUT = sys.argv[1:8]
N = lambda s: re.sub(r"[\s#*>|`_\-]+", " ", s).strip().lower()
def row(p, lab, html, split):
    b = p["blocks"]; seen, keep = set(), []
    for i in lab["main_ids"]:
        n = N(b[i])
        if n not in seen: keep.append(b[i]); seen.add(n)
    return {"file_id": p["file_id"], "split": split, "url": p["url"], "language": p["language"], "second": p["second"],
            "page_type": lab["type"], "labelled_by": lab["model"], "main_content": "\n\n".join(keep),
            "blocks": b, "main_ids": lab["main_ids"], "html": html}
os.makedirs(OUT, exist_ok=True)
rows = {"train": [], "dev": [], "test": []}
for l in open(LP, encoding="utf-8"):
    p = json.loads(l); h = os.path.join(GD, p["split"], "html", p["file_id"] + ".html")
    if not os.path.exists(h): continue
    rows[p["split"]].append(row(p, json.load(open(os.path.join(LL, p["file_id"] + ".json"))), open(h, "rb").read(), p["split"]))
for l in open(TP, encoding="utf-8"):
    p = json.loads(l)
    rows["train"].append(row(p, json.load(open(os.path.join(TL, p["file_id"] + ".json"))), open(os.path.join(TH, p["file_id"] + ".html"), "rb").read(), "train"))
for s, r in rows.items():
    pq.write_table(pa.Table.from_pylist(r), os.path.join(OUT, s + ".parquet"), compression="zstd", row_group_size=200)
    print(s, len(r), sum(not x["main_content"].strip() for x in r), "empty")
