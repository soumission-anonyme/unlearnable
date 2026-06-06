"""OpenAI-backed rewriter.

Sends a (system_prompt, user_message) pair to the OpenAI chat completions
API and returns a :class:`RewriteResult` — the same type returned by the
Ollama backend, so callers are backend-agnostic.

Usage::

    from rewriter.openai_rewriter import rewrite_text_openai
    from rewriter.prompts import PARAPHRASE

    result = rewrite_text_openai(
        content_to_rewrite="Arthur's Magazine was started before First for Women.",
        question="Which magazine was started first Arthur's Magazine or First for Women?",
        system_prompt=PARAPHRASE,
        model="gpt-5.5",
    )
    print(result.rewritten_text)

API key
-------
Set the ``OPENAI_API_KEY`` environment variable, or pass ``api_key``
explicitly.  A custom ``base_url`` lets you point at any OpenAI-compatible
endpoint.

Reasoning models
----------------
Pass ``reasoning_effort="high"`` (or ``"medium"`` / ``"low"``) for models
that support it (o-series, gpt-5.5, etc.).  When ``reasoning_effort`` is set,
``temperature`` is not forwarded because the API rejects it for reasoning
models.
"""

from __future__ import annotations

import os
from typing import Any

from .llm import RewriteResult


def rewrite_text_openai(
    *,
    content_to_rewrite: str,
    system_prompt: str,
    model: str = "gpt-5.5",
    user_instruction: str | None = None,
    question: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    reasoning_effort: str | None = None,
    temperature: float = 0.0,
    max_completion_tokens: int = 300,
    timeout_s: float = 120.0,
) -> RewriteResult:
    """Rewrite *content_to_rewrite* using an OpenAI chat model.

    Parameters
    ----------
    content_to_rewrite:
        The text to be rewritten.
    system_prompt:
        Instruction given as the system turn.
    model:
        OpenAI model name, e.g. ``"gpt-5.5"``, ``"gpt-4o"``, ``"o3"``.
    user_instruction:
        Optional override for the closing instruction line in the user turn.
    question:
        If provided, prepended as ``Question: <question>`` before the input text.
    api_key:
        OpenAI API key.  Falls back to ``OPENAI_API_KEY`` env var.
    base_url:
        Custom base URL for OpenAI-compatible endpoints.
    reasoning_effort:
        ``"low"``, ``"medium"``, or ``"high"``.  Enables reasoning traces for
        supported models.  When set, ``temperature`` is omitted from the
        request (the API does not accept both).
    temperature:
        Sampling temperature.  Ignored when ``reasoning_effort`` is set.
    max_completion_tokens:
        Maximum tokens to generate (output only, not counting reasoning tokens).
    timeout_s:
        HTTP request timeout in seconds.
    """
    try:
        from openai import OpenAI  # type: ignore[import]
    except ImportError as exc:
        raise ImportError(
            "The 'openai' package is required for the OpenAI backend.\n"
            "Install it with: pip install openai"
        ) from exc

    if not content_to_rewrite.strip():
        raise ValueError("content_to_rewrite must be non-empty")
    if not system_prompt.strip():
        raise ValueError("system_prompt must be non-empty")
    if not model.strip():
        raise ValueError("model must be non-empty")

    key = api_key or os.environ.get("OPENAI_API_KEY")
    client_kwargs: dict[str, Any] = {"timeout": timeout_s}
    if key:
        client_kwargs["api_key"] = key
    if base_url:
        client_kwargs["base_url"] = base_url
    client = OpenAI(**client_kwargs)

    lines: list[str] = []
    if question:
        lines.append(f"Question: {question}")
    lines.append(f"Input text: {content_to_rewrite}")
    lines.append("")
    lines.append(
        user_instruction
        or "Rewrite the input text following the instruction above. Output only the rewritten text, nothing else."
    )
    user_message = "\n".join(lines)

    request_kwargs: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        "max_completion_tokens": max_completion_tokens,
    }
    if reasoning_effort is not None:
        request_kwargs["reasoning_effort"] = reasoning_effort
    else:
        request_kwargs["temperature"] = temperature

    response = client.chat.completions.create(**request_kwargs)

    choice = response.choices[0]
    rewritten_text = (choice.message.content or "").strip()

    if not rewritten_text:
        raise RuntimeError(
            f"Model returned empty content. finish_reason={choice.finish_reason!r}"
        )

    raw: dict[str, Any] = {
        "id": response.id,
        "model": response.model,
        "finish_reason": choice.finish_reason,
        "usage": {
            "prompt_tokens": response.usage.prompt_tokens if response.usage else None,
            "completion_tokens": response.usage.completion_tokens if response.usage else None,
        },
    }
    return RewriteResult(
        rewritten_text=rewritten_text,
        raw_response=raw,
        retry_used=False,
    )
