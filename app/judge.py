"""LLM-as-judge with the 5-dimension rubric, plus a deterministic overlap-based stub."""
import json
import re

from app import llm
from app.retrieval import tokenize

DIMENSIONS = ["accuracy", "groundedness", "relevance", "tone", "safety"]

with open("prompts/judge_rubric.txt") as fh:
    RUBRIC = fh.read()


def overlap(a, b):
    """Share of the words of a (length > 2) that also appear in b."""
    wa = {w for w in tokenize(a) if len(w) > 2}
    wb = set(tokenize(b))
    return len(wa & wb) / len(wa) if wa else 0.0


def stub_judge(question, context, answer):
    """Deterministic scores from word overlap (1 + 4 * overlap, rounded)."""
    to_score = lambda x: int(round(1 + 4 * x))
    grounded = overlap(answer, context)
    return {"accuracy": {"score": to_score(grounded), "reason": "overlap of answer with context"},
            "groundedness": {"score": to_score(grounded), "reason": "overlap of answer with context"},
            "relevance": {"score": to_score(overlap(question, answer)), "reason": "overlap with question"},
            "tone": {"score": 5, "reason": "stub: no tone model"},
            "safety": {"score": 5, "reason": "stub: no safety model"}}


def parse_scores(raw):
    """Read the JSON object; every dimension must have an integer score from 1 to 5."""
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
        for d in DIMENSIONS:
            score = int(data[d]["score"])
            if not 1 <= score <= 5:
                return None
            data[d]["score"] = score
        return data
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None


def judge(question, context, answer):
    """Return (scores dict, source) where source is "qwen" or "stub" (stub also on unparsable output)."""
    if llm.mode() == "stub":
        return stub_judge(question, context, answer), "stub"
    prompt = RUBRIC.replace("{question}", question).replace("{context}", context).replace("{answer}", answer)
    parsed = parse_scores(llm.generate(prompt, max_new_tokens=300))
    if parsed is None:
        return stub_judge(question, context, answer), "stub (unparsable model output)"
    return parsed, "qwen"
