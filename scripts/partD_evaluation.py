"""Part D task 6: judge the assistant's answers, component-wise failure table, human vs judge.

Run from the repository root (after partD_build_index.py):  PYTHONPATH=. python scripts/partD_evaluation.py
"""
import json

import numpy as np
import pandas as pd

from app import llm
from app.assistant import answer
from app.judge import DIMENSIONS, judge
from app.retrieval import RETRIEVERS, BEST_RETRIEVER
from src.report_utils import show

# Krishnkant's own accuracy grades (1-5) for 8 answers, keyed by golden question number (1-16).
# TODO (Krishnkant): read the answers printed below, grade 8 of them yourself, fill this dict, re-run.
HUMAN_ACCURACY = {1: 1, 2: 5, 4: 4, 7: 1, 10: 2, 12: 1, 13: 5, 16: 1}

print("LLM mode:", llm.mode(), "| retriever:", BEST_RETRIEVER)
golden = json.load(open("data/golden_set.json"))
rows, scores = [], []
for n, q in enumerate(golden, start=1):
    res = answer(q["question"])
    top3 = [d for d, _ in RETRIEVERS[BEST_RETRIEVER](q["question"])[:3]]
    context = res.get("context", "")
    s, source = judge(q["question"], context, res["answer"])
    scores.append({d: s[d]["score"] for d in DIMENSIONS})
    rows.append({"q": n, "expected": q["expected_doc_id"], "hit_at_3": "yes" if q["expected_doc_id"] in top3 else "no",
                 "threshold_guard": "refused" if res["refused"] else f"answered ({res['top_similarity']:.3f})",
                 "judge_accuracy": s["accuracy"]["score"], "judge_source": source})
    print(f"\nQ{n}: {q['question']}\n  sources {res['sources']}\n  A: {res['answer']}\n"
          f"  judge: { {d: s[d]['score'] for d in DIMENSIONS} } | accuracy reason: {s['accuracy']['reason']}")

score_df = pd.DataFrame(scores)
show("Judge: mean score per dimension (16 golden answers)",
     pd.DataFrame({"dimension": DIMENSIONS, "mean_score": score_df.mean().to_numpy()}))
table = pd.DataFrame(rows)
show("Component-wise failure table", table)
print("Judge outputs that fell back to the stub:", int((table["judge_source"] != "qwen").sum()), "of 16")

if HUMAN_ACCURACY:
    qs = sorted(HUMAN_ACCURACY)
    human = np.array([HUMAN_ACCURACY[q] for q in qs])
    judged = table.set_index("q").loc[qs, "judge_accuracy"].to_numpy()
    show("Human vs judge accuracy", pd.DataFrame({"q": qs, "human": human, "judge": judged,
                                                  "abs_diff": np.abs(human - judged)}))
    print(f"Mean absolute difference: {np.abs(human - judged).mean():.3f}; "
          f"share within one point: {(np.abs(human - judged) <= 1).mean():.3f}")
else:
    print("\nHUMAN_ACCURACY is empty: grade 8 answers yourself, fill the dict at the top, and re-run.")
