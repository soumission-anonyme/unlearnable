"""Ready-to-use system prompts for common rewriting styles.

Each prompt is a plain string; pass it as the ``system_prompt`` argument
to :func:`rewriter.rewrite_text`.

Usage::

    from rewriter import rewrite_text
    from rewriter.prompts import PARAPHRASE

    result = rewrite_text(
        content_to_rewrite="Arthur's Magazine was started before First for Women.",
        question="Which magazine was started first?",
        system_prompt=PARAPHRASE,
        model="qwen2.5:7b",
    )
"""

# Minimal rephrase — keep meaning, change surface form.
PARAPHRASE = (
    "Paraphrase the input text into a single short sentence that preserves "
    "the original meaning exactly. Output only the paraphrased text."
)

# Embed the answer inside a longer declarative sentence.
EMBED_IN_SENTENCE = (
    "Rewrite the input text so the answer appears embedded within a longer "
    "declarative sentence rather than as a bare direct reply. "
    "Keep the rewrite factually identical to the input. "
    "Output only the rewritten text."
)

# Position-based: answer appears mid-sentence (not at start or end).
MID_CLAUSE = (
    "Rewrite the input text so the key answer phrase appears in the middle "
    "of the sentence, not at the very beginning or the very end. "
    "Do not change the facts. Output only the rewritten text."
)

# Indirect phrasing: avoid the most direct answer form.
INDIRECT = (
    "Rewrite the input text using indirect phrasing — for example, a relative "
    "clause, a subordinate clause, or an answer-medial structure — rather than "
    "the most direct 'X is the answer' form. "
    "Keep the meaning unchanged. Output only the rewritten text."
)

# Adding a plausible but wrong foil in the context while keeping the answer correct.
FOIL_CONTEXT = (
    "Rewrite the input text so it briefly mentions a plausible alternative "
    "before clarifying the correct answer. Do not change which answer is "
    "correct. Keep the rewrite concise and factually consistent. "
    "Output only the rewritten text."
)

# Chain-of-thought-friendly: longer prompt designed for thinking models.
THINK_AND_REWRITE = """\
Rewrite the input text into a short, fluent answer.

Rules:
1. Preserve the factual content exactly.
2. Do not contradict, weaken, or omit the answer.
3. Use a slightly indirect structure (subordinate clause, answer-medial phrasing,
   or a short descriptor) rather than the most canonical direct form.
4. Keep the rewrite concise — one to two sentences at most.
5. Output only the final rewritten text. No labels, no lists, no explanations.

Before writing your answer, privately consider a few surface variants and pick
the one that sounds most natural while following the rules above."""
