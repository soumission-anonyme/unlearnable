"""Ollama-backed LLM rewriter.

Sends a (system_prompt, user_message) pair to a locally running Ollama
server and returns the rewritten text.  The user_message is assembled from
the optional question and the text to rewrite; everything else is handled
by the system prompt.

Usage::

    from rewriter import rewrite_text

    result = rewrite_text(
        content_to_rewrite="Arthur's Magazine was started before First for Women.",
        question="Which magazine was started first Arthur's Magazine or First for Women?",
        system_prompt="Rewrite the answer. Output only the rewritten text.",
        model="qwen2.5:7b",
    )
    print(result.rewritten_text)
"""

from __future__ import annotations

import json
import time
import urllib.request
from dataclasses import dataclass
from typing import Any


DEFAULT_BASE_URL = "http://127.0.0.1:11434"


@dataclass(slots=True)
class RewriteResult:
    rewritten_text: str
    raw_response: dict[str, Any]
    retry_used: bool
    thinking_text: str = ""


def wait_for_ollama(base_url: str = DEFAULT_BASE_URL, timeout_s: int = 30) -> None:
    """Block until the Ollama server at *base_url* responds, or raise."""
    deadline = time.time() + timeout_s
    last_error: Exception | None = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/api/tags", timeout=3):
                return
        except Exception as exc:
            last_error = exc
            time.sleep(1)
    raise RuntimeError(f"Ollama not ready at {base_url}: {last_error}")


def _chat_once(
    *,
    base_url: str,
    model: str,
    system_prompt: str,
    user_message: str,
    think: bool | str | None,
    temperature: float,
    num_predict: int,
    timeout_s: int,
) -> dict[str, Any]:
    payload = json.dumps(
        {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            "stream": False,
            "think": think,
            "options": {
                "temperature": temperature,
                "num_predict": num_predict,
            },
        }
    ).encode()
    req = urllib.request.Request(
        f"{base_url}/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read())


def rewrite_text(
    *,
    content_to_rewrite: str,
    system_prompt: str,
    model: str,
    user_instruction: str | None = None,
    question: str | None = None,
    base_url: str = DEFAULT_BASE_URL,
    think: bool | str | None = None,
    temperature: float = 0.0,
    num_predict: int = 300,
    retry_num_predict: int | None = None,
    timeout_s: int = 600,
    wait_for_server: bool = True,
    wait_timeout_s: int = 30,
) -> RewriteResult:
    """Rewrite *content_to_rewrite* using the model at *base_url*.

    Parameters
    ----------
    content_to_rewrite:
        The text to be rewritten.
    system_prompt:
        Instruction given as the system turn; defines the rewriting style.
    model:
        Ollama model tag, e.g. ``"qwen2.5:7b"`` or ``"llama3.1:8b"``.
    user_instruction:
        Optional override for the closing instruction line in the user turn.
        Defaults to a generic "output only the rewritten text" directive.
    question:
        If provided, prepended as ``Question: <question>`` before the input
        text so the model has full context.
    base_url:
        Ollama server base URL.
    think:
        Passed through to Ollama's ``think`` field.  Set ``True`` to enable
        chain-of-thought for models that support it (e.g. QwQ, DeepSeek-R1).
    temperature:
        Sampling temperature.  0.0 for greedy / deterministic output.
    num_predict:
        Maximum tokens to generate.
    retry_num_predict:
        Token budget for an automatic retry when a thinking model returns
        empty content.  Defaults to ``max(num_predict * 2, 1200)``.
    timeout_s:
        Per-request HTTP timeout in seconds.
    wait_for_server:
        If True, wait up to *wait_timeout_s* seconds for Ollama to be ready.
    wait_timeout_s:
        Timeout for the server readiness check.
    """
    if not content_to_rewrite.strip():
        raise ValueError("content_to_rewrite must be non-empty")
    if not system_prompt.strip():
        raise ValueError("system_prompt must be non-empty")
    if not model.strip():
        raise ValueError("model must be non-empty")

    if wait_for_server:
        wait_for_ollama(base_url=base_url, timeout_s=wait_timeout_s)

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

    response = _chat_once(
        base_url=base_url,
        model=model,
        system_prompt=system_prompt,
        user_message=user_message,
        think=think,
        temperature=temperature,
        num_predict=num_predict,
        timeout_s=timeout_s,
    )
    message = response.get("message", {})
    rewritten_text = str(message.get("content", "")).strip()
    thinking_text = str(message.get("thinking", "")).strip()

    if rewritten_text:
        return RewriteResult(
            rewritten_text=rewritten_text,
            raw_response=response,
            retry_used=False,
            thinking_text=thinking_text,
        )

    # Thinking models sometimes exhaust their budget before emitting content.
    if thinking_text and think not in {None, False}:
        retry_response = _chat_once(
            base_url=base_url,
            model=model,
            system_prompt=system_prompt,
            user_message=user_message,
            think=think,
            temperature=temperature,
            num_predict=retry_num_predict or max(num_predict * 2, 1200),
            timeout_s=timeout_s,
        )
        retry_msg = retry_response.get("message", {})
        retry_text = str(retry_msg.get("content", "")).strip()
        retry_thinking = str(retry_msg.get("thinking", "")).strip()
        if retry_text:
            return RewriteResult(
                rewritten_text=retry_text,
                raw_response=retry_response,
                retry_used=True,
                thinking_text=retry_thinking,
            )
        response = retry_response
        thinking_text = retry_thinking

    raise RuntimeError(
        "Model returned empty content."
        f" done_reason={response.get('done_reason')!r}"
    )
