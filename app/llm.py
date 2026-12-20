"""The local language model (Qwen 2.5 0.5B Instruct) with a deterministic stub fallback.

Set the environment variable LLM_MODE=stub to force the stub (keyword rules / top policy text /
overlap judge). By default the real model is used if it can be loaded, otherwise the stub.
"""
import os

import torch

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
_model = None
_tokenizer = None
_mode = None


def mode():
    """Return "qwen" or "stub" (decided once, on first use)."""
    global _model, _tokenizer, _mode
    if _mode is not None:
        return _mode
    if os.environ.get("LLM_MODE", "").lower() == "stub":
        _mode = "stub"
        return _mode
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.manual_seed(42)
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        _model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
        _model.eval()
        _mode = "qwen"
    except Exception as err:          # no download possible / not enough memory
        print(f"[llm] could not load {MODEL_NAME} ({err.__class__.__name__}); using the stub")
        _mode = "stub"
    return _mode


def generate(prompt, max_new_tokens=60):
    """Greedy (deterministic) generation for one user prompt. Only call when mode() == "qwen"."""
    messages = [{"role": "user", "content": prompt}]
    inputs = _tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                            return_dict=True, return_tensors="pt")
    with torch.no_grad():
        out = _model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    new_tokens = out[0][inputs["input_ids"].shape[1]:]
    return _tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
