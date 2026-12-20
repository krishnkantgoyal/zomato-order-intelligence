"""Part D task 3: compare four retrievers on the 16 golden questions (rank table, Hit@3, MRR).

Run from the repository root (after partD_build_index.py):  PYTHONPATH=. python scripts/partD_retrieval.py
"""
import json

import pandas as pd

from app.retrieval import RETRIEVERS, bm25, dense, tokenize
from src.report_utils import show

golden = json.load(open("data/golden_set.json"))
rows = []
for q in golden:
    row = {"question": q["question"], "expected": q["expected_doc_id"]}
    for name, fn in RETRIEVERS.items():
        ids = [doc_id for doc_id, _ in fn(q["question"])][:10]
        row[name] = ids.index(q["expected_doc_id"]) + 1 if q["expected_doc_id"] in ids else "miss"
    rows.append(row)
table = pd.DataFrame(rows)
show("Rank of the expected document (miss = not in top 10)", table)

summary = []
for name in RETRIEVERS:
    ranks = table[name]
    hit3 = sum(1 for r in ranks if r != "miss" and r <= 3) / len(ranks)
    mrr = sum(1 / r for r in ranks if r != "miss") / len(ranks)
    summary.append({"retriever": name, "hit_rate_at_3": hit3, "mrr": mrr})
show("Hit Rate at 3 and Mean Reciprocal Rank", pd.DataFrame(summary))

# Material for the failure analyses: every question some retriever puts outside the top 3.
print("\nQuestions ranked outside the top 3 by at least one retriever:")
for row in rows:
    bad = [n for n in RETRIEVERS if row[n] == "miss" or row[n] > 3]
    if bad:
        q = row["question"]
        print(f"- {q!r} (expected {row['expected']}): outside top 3 for {bad}; ranks "
              f"{ {n: row[n] for n in RETRIEVERS} }")
        print(f"    query tokens: {tokenize(q)}")
        print(f"    dense top 3: {[(d, round(s, 3)) for d, s in dense(q)[:3]]}")
        print(f"    bm25 top 3:  {[(d, round(s, 3)) for d, s in bm25(q)[:3]]}")
