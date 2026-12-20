"""Ticket triage with a prompt (zero-shot or few-shot) and the local model or the stub."""
import json
import re

from app import llm

LABELS = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]

# Stub rules: the first label whose keywords appear in the text wins.
STUB_RULES = [
    ("payment_failure", ["deducted", "debited", "charged", "payment", "declined"]),
    ("refund", ["refund", "money back", "reimburse"]),
    ("wrong_item", ["missing", "wrong", "different", "someone else"]),
    ("food_quality", ["cold", "stale", "tasted", "hair", "soggy", "oily", "quality"]),
    ("account", ["log in", "account", "phone number", "otp", "address"]),
    ("delivery_delay", ["late", "rider", "waiting", "delivery time", "after an hour"]),
]


def load_prompt(path):
    with open(path) as fh:
        return fh.read()


def parse_label(raw):
    """Find the first {...} in the output, read "category", check it is an allowed label."""
    match = re.search(r"\{.*?\}", raw, flags=re.DOTALL)
    if not match:
        return None
    try:
        label = json.loads(match.group(0)).get("category")
    except (json.JSONDecodeError, AttributeError):
        return None
    return label if label in LABELS else None


def classify_ticket(text, prompt):
    """Return (label or None, raw model output). None means an invalid / unparsable output."""
    if llm.mode() == "stub":
        lower = text.lower()
        for label, words in STUB_RULES:
            if any(w in lower for w in words):
                return label, json.dumps({"category": label})
        return None, ""
    raw = llm.generate(prompt.replace("{ticket}", text), max_new_tokens=20)
    return parse_label(raw), raw
