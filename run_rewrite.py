"""Dataset-level rewriting runner.

Rewrites every answer in a chosen dataset using either a locally hosted LLM
(Ollama) or the OpenAI API, and writes results to a JSONL file.

Usage
-----
Ollama (default):

    python run_rewrite.py \\
        --dataset hotpotqa --split validation \\
        --model qwen2.5:7b --prompt paraphrase \\
        --output out/hotpotqa_paraphrase.jsonl

OpenAI (GPT-5.5):

    python run_rewrite.py \\
        --backend openai --model gpt-5.5 \\
        --dataset hotpotqa --split validation \\
        --prompt paraphrase

OpenAI with reasoning:

    python run_rewrite.py \\
        --backend openai --model gpt-5.5 \\
        --reasoning-effort high \\
        --dataset truthfulqa --prompt think

All supported datasets: hotpotqa, truthfulqa, simplequestions, freshqa.
All built-in prompts: paraphrase, embed, mid_clause, indirect, foil, think.

Pass --prompt-file /path/to/prompt.txt to use a custom system prompt.
The OpenAI API key is read from OPENAI_API_KEY env var or --api-key.

Output format
-------------
Each JSONL line is a JSON object::

    {
        "question": "...",
        "original_answer": "...",
        "rewritten_answer": "...",
        "retry_used": false,
        "meta": { ... }
    }

Samples with empty answers are written with ``"rewritten_answer": null`` and
``"error": "<reason>"``.  Samples that raise exceptions are recorded similarly
so the run does not abort mid-dataset.
"""

from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path
from typing import Iterable

from loaders import (
    DatasetSample,
    load_freshqa,
    load_hotpotqa,
    load_simplequestions,
    load_truthfulqa,
)
from rewriter import rewrite_text, rewrite_text_openai
from rewriter.prompts import (
    EMBED_IN_SENTENCE,
    FOIL_CONTEXT,
    INDIRECT,
    MID_CLAUSE,
    PARAPHRASE,
    THINK_AND_REWRITE,
)


BUILTIN_PROMPTS: dict[str, str] = {
    "paraphrase": PARAPHRASE,
    "embed": EMBED_IN_SENTENCE,
    "mid_clause": MID_CLAUSE,
    "indirect": INDIRECT,
    "foil": FOIL_CONTEXT,
    "think": THINK_AND_REWRITE,
}


def _get_samples(
    dataset: str,
    split: str,
    limit: int | None,
) -> Iterable[DatasetSample]:
    if dataset == "hotpotqa":
        return load_hotpotqa(split=split, limit=limit)
    if dataset == "truthfulqa":
        return load_truthfulqa(limit=limit)
    if dataset == "simplequestions":
        return load_simplequestions(split=split, limit=limit)
    if dataset == "freshqa":
        return load_freshqa(limit=limit)
    raise ValueError(f"Unknown dataset: {dataset!r}")


def run(
    *,
    dataset: str,
    split: str,
    model: str,
    system_prompt: str,
    output_path: Path,
    limit: int | None,
    backend: str,
    # ollama-only
    base_url: str,
    think: bool,
    # openai-only
    api_key: str | None,
    reasoning_effort: str | None,
    # shared
    temperature: float,
    num_predict: int,
) -> None:
    samples = list(_get_samples(dataset, split, limit))
    total = len(samples)
    print(f"Loaded {total} samples from {dataset}/{split} (backend={backend})", flush=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as fout:
        for idx, sample in enumerate(samples, 1):
            record: dict = {
                "question": sample.question,
                "original_answer": sample.answer,
                "rewritten_answer": None,
                "retry_used": False,
                "meta": sample.meta,
            }

            if not sample.answer.strip():
                record["error"] = "empty answer — skipped"
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                print(f"[{idx}/{total}] SKIP (empty answer)", flush=True)
                continue

            try:
                if backend == "openai":
                    result = rewrite_text_openai(
                        content_to_rewrite=sample.answer,
                        question=sample.question,
                        system_prompt=system_prompt,
                        model=model,
                        api_key=api_key,
                        reasoning_effort=reasoning_effort,
                        temperature=temperature,
                        max_completion_tokens=num_predict,
                    )
                else:
                    result = rewrite_text(
                        content_to_rewrite=sample.answer,
                        question=sample.question,
                        system_prompt=system_prompt,
                        model=model,
                        base_url=base_url,
                        think=think or None,
                        temperature=temperature,
                        num_predict=num_predict,
                        wait_for_server=(idx == 1),
                    )
                record["rewritten_answer"] = result.rewritten_text
                record["retry_used"] = result.retry_used
            except Exception:
                record["error"] = traceback.format_exc()
                print(f"[{idx}/{total}] ERROR — {sample.question[:60]!r}", flush=True)

            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            if idx % 100 == 0 or idx == total:
                print(f"[{idx}/{total}] done", flush=True)

    print(f"\nWrote {total} records to {output_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rewrite dataset answers with a locally hosted LLM (Ollama) or OpenAI."
    )
    # --- backend selection ---
    parser.add_argument(
        "--backend",
        choices=["ollama", "openai"],
        default="ollama",
        help="Inference backend (default: ollama).",
    )
    # --- dataset ---
    parser.add_argument(
        "--dataset",
        choices=["hotpotqa", "truthfulqa", "simplequestions", "freshqa"],
        default="hotpotqa",
        help="Dataset to rewrite (default: hotpotqa).",
    )
    parser.add_argument(
        "--split",
        default="validation",
        help="Dataset split: train / validation / test (default: validation).",
    )
    # --- model ---
    parser.add_argument(
        "--model",
        default=None,
        help="Model name. Defaults to 'qwen2.5:7b' for ollama, 'gpt-5.5' for openai.",
    )
    # --- prompt ---
    parser.add_argument(
        "--prompt",
        choices=list(BUILTIN_PROMPTS),
        default="paraphrase",
        help="Built-in system prompt (default: paraphrase).",
    )
    parser.add_argument(
        "--prompt-file",
        type=Path,
        default=None,
        help="Plain-text file with a custom system prompt; overrides --prompt.",
    )
    # --- output ---
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSONL path (default: out/<dataset>_<prompt>.jsonl).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Max samples to process.",
    )
    # --- ollama options ---
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:11434",
        help="Ollama server base URL (default: http://127.0.0.1:11434).",
    )
    parser.add_argument(
        "--think",
        action="store_true",
        help="[ollama] Enable chain-of-thought for thinking-capable models.",
    )
    # --- openai options ---
    parser.add_argument(
        "--api-key",
        default=None,
        help="[openai] API key. Falls back to OPENAI_API_KEY env var.",
    )
    parser.add_argument(
        "--reasoning-effort",
        choices=["low", "medium", "high"],
        default=None,
        help="[openai] Reasoning effort for models that support it (e.g. gpt-5.5, o3).",
    )
    # --- shared generation options ---
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (default: 0.0). Ignored for openai when --reasoning-effort is set.",
    )
    parser.add_argument(
        "--num-predict",
        type=int,
        default=300,
        help="Max tokens to generate per sample (default: 300).",
    )

    args = parser.parse_args()

    model = args.model or ("gpt-5.5" if args.backend == "openai" else "qwen2.5:7b")

    if args.prompt_file:
        system_prompt = args.prompt_file.read_text(encoding="utf-8").strip()
        prompt_label = args.prompt_file.stem
    else:
        system_prompt = BUILTIN_PROMPTS[args.prompt]
        prompt_label = args.prompt

    output_path: Path = args.output or Path("out") / f"{args.dataset}_{prompt_label}.jsonl"

    run(
        dataset=args.dataset,
        split=args.split,
        model=model,
        system_prompt=system_prompt,
        output_path=output_path,
        limit=args.limit,
        backend=args.backend,
        base_url=args.base_url,
        think=args.think,
        api_key=args.api_key,
        reasoning_effort=args.reasoning_effort,
        temperature=args.temperature,
        num_predict=args.num_predict,
    )


if __name__ == "__main__":
    main()
