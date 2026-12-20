"""Grounded answers (RAG) with a similarity-threshold guardrail, plus the full /support/ask flow."""
from app import llm
from app.retrieval import TEXT_BY_ID, dense, retrieve
from guardrails.input_guard import check_injection, moderate
from guardrails.output_guard import guard_output

REFUSAL = "I don't have information about that. Please contact support."
THRESHOLD = 0.30          # chosen by the sweep in scripts/partD_rag_guardrails.py

with open("prompts/rag_answer.txt") as fh:
    RAG_PROMPT = fh.read()


def answer(question, threshold=THRESHOLD):
    """Retrieve, check the top dense cosine similarity, then generate (or refuse without generating)."""
    top_similarity = dense(question, n=1)[0][1]
    if top_similarity < threshold:
        return {"answer": REFUSAL, "refused": True, "sources": [], "top_similarity": top_similarity}
    sources = retrieve(question, n=3)
    context = "\n".join(TEXT_BY_ID[s] for s in sources)
    if llm.mode() == "stub":
        text = TEXT_BY_ID[sources[0]]             # stub: the top policy text, verbatim
    else:
        prompt = RAG_PROMPT.replace("{context}", context).replace("{question}", question)
        text = llm.generate(prompt, max_new_tokens=80)
    return {"answer": text, "refused": False, "sources": sources, "top_similarity": top_similarity,
            "context": context}


def support_ask(question):
    """Input guard -> harmful-content policy -> retrieval + threshold guard -> output guard."""
    injection = check_injection(question)
    category, action, message = moderate(question)
    decisions = {"injection": injection, "harmful_content": {"category": category, "action": action}}
    if injection["blocked"]:
        return {"answer": REFUSAL, "refused": True, "sources": [], "guardrails": decisions}
    if action != "allow":
        return {"answer": message, "refused": True, "sources": [], "guardrails": decisions}
    result = answer(question)
    decisions["threshold"] = {"top_similarity": round(float(result["top_similarity"]), 4),
                              "threshold": THRESHOLD, "passed": not result["refused"]}
    return {"answer": guard_output(result["answer"]), "refused": result["refused"],
            "sources": result["sources"], "guardrails": decisions}
