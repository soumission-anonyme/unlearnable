"""Minimal single-sample example.

Shows the core LLM rewrite call and each dataset loader.
Run from the repo root with Ollama serving locally:

    python example.py
"""

from __future__ import annotations

from rewriter import rewrite_text
from rewriter.prompts import PARAPHRASE, INDIRECT, THINK_AND_REWRITE

# ---------------------------------------------------------------------------
# 1. Single rewrite call — the minimal usage pattern
# ---------------------------------------------------------------------------

QUESTION = "Which magazine was started first Arthur's Magazine or First for Women?"
ANSWER = "Arthur's Magazine was started before First for Women."

print("=== Single rewrite (PARAPHRASE prompt) ===")
result = rewrite_text(
    content_to_rewrite=ANSWER,
    question=QUESTION,
    system_prompt=PARAPHRASE,
    model="qwen2.5:7b",
    think=False,
    temperature=0.0,
    num_predict=200,
)
print(f"  original : {ANSWER}")
print(f"  rewritten: {result.rewritten_text}")
print()

# ---------------------------------------------------------------------------
# 2. Switching prompts
# ---------------------------------------------------------------------------

print("=== Same sample, INDIRECT prompt ===")
result2 = rewrite_text(
    content_to_rewrite=ANSWER,
    question=QUESTION,
    system_prompt=INDIRECT,
    model="qwen2.5:7b",
)
print(f"  rewritten: {result2.rewritten_text}")
print()

# ---------------------------------------------------------------------------
# 3. Using a thinking model (set think=True for supported models)
# ---------------------------------------------------------------------------

print("=== THINK_AND_REWRITE prompt with think=True ===")
result3 = rewrite_text(
    content_to_rewrite=ANSWER,
    question=QUESTION,
    system_prompt=THINK_AND_REWRITE,
    model="qwen2.5:7b",  # replace with a thinking-capable model if available
    think=True,
    num_predict=600,
)
print(f"  rewritten : {result3.rewritten_text}")
print(f"  retry_used: {result3.retry_used}")
print()

# ---------------------------------------------------------------------------
# 4. Dataset loaders — peek at the first sample from each dataset
# ---------------------------------------------------------------------------

print("=== Dataset loader previews (first sample each) ===")

from loaders import load_hotpotqa, load_truthfulqa, load_simplequestions, load_freshqa

for name, loader in [
    ("HotpotQA",       load_hotpotqa(split="validation", limit=1)),
    ("TruthfulQA",     load_truthfulqa(limit=1)),
    ("SimpleQuestions",load_simplequestions(split="valid", limit=1)),
    ("FreshQA",        load_freshqa(limit=1)),
]:
    sample = next(iter(loader))
    print(f"  [{name}]")
    print(f"    Q: {sample.question}")
    print(f"    A: {sample.answer}")
    print()
