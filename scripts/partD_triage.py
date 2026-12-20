"""Part D task 1: zero-shot vs few-shot ticket triage on the same 100 sampled tickets.

Run from the repository root:  PYTHONPATH=. python scripts/partD_triage.py
"""
import re

import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from app import llm
from app.triage import LABELS, classify_ticket, load_prompt
from src.report_utils import show

tickets = pd.read_csv("data/tickets.csv")
sample = tickets.sample(100, random_state=42)
print(f"LLM mode: {llm.mode()} | evaluation tickets: {len(sample)} | distinct texts overall: "
      f"{tickets['text'].nunique()}")
print("Sample category counts:", sample["category"].value_counts().to_dict())

zero = load_prompt("prompts/triage_zero_shot.txt")
few = load_prompt("prompts/triage_few_shot.txt")

# Few-shot example texts must not occur in the 100 evaluation tickets (compare TEXT, not ids).
examples = re.findall(r"^Ticket: (.+)$", few, flags=re.MULTILINE)
examples = [e for e in examples if e != "{ticket}"]
assert len(examples) == 6
overlap = set(examples) & set(sample["text"])
assert not overlap, f"few-shot examples found in the evaluation sample: {overlap}"
print(f"Few-shot examples ({len(examples)}) are text-disjoint from the evaluation sample (asserted).")

for name, prompt in [("zero-shot", zero), ("few-shot", few)]:
    preds, raws = [], []
    for text in sample["text"]:
        label, raw = classify_ticket(text, prompt)
        preds.append(label)
        raws.append(raw)
    preds = pd.Series(preds, index=sample.index)
    valid = preds.notna()
    accuracy = (preds == sample["category"]).mean()        # an invalid output counts as wrong
    print(f"\n## {name}: accuracy {accuracy:.2f}, invalid outputs {(~valid).sum()} "
          f"(rate {(~valid).mean():.2f})")
    y_pred = preds.fillna("INVALID")
    p, r, _, support = precision_recall_fscore_support(sample["category"], y_pred, labels=LABELS,
                                                       average=None, zero_division=0)
    show(f"{name}: per-class precision and recall",
         pd.DataFrame({"category": LABELS, "precision": p, "recall": r, "support": support}))
    cm = confusion_matrix(sample["category"], y_pred, labels=LABELS)
    show(f"{name}: confusion matrix (rows = actual, columns = predicted; invalid outputs not shown)",
         pd.DataFrame(cm, index=LABELS, columns=LABELS), index=True)
    bad = [r for r, v in zip(raws, valid) if not v][:3]
    if bad:
        print("Examples of invalid raw outputs:", bad)
