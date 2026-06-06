"""TruthfulQA loader.

HuggingFace dataset: ``truthful_qa`` (config ``generation`` or
``multiple_choice``).

We use the ``generation`` config and take ``best_answer`` as the canonical
answer to rewrite.

Split: ``validation`` only (the dataset has no official train split).
"""

from __future__ import annotations

from typing import Iterable

from datasets import load_dataset  # type: ignore[import]

from .base import DatasetSample


def load_truthfulqa(
    limit: int | None = None,
    config: str = "generation",
) -> Iterable[DatasetSample]:
    """Yield :class:`DatasetSample` objects from TruthfulQA.

    Parameters
    ----------
    limit:
        If given, stop after this many samples.
    config:
        ``"generation"`` (default) or ``"multiple_choice"``.
        For ``"multiple_choice"`` the answer field is the first correct choice.
    """
    ds = load_dataset("truthful_qa", config, split="validation", trust_remote_code=True)
    for i, row in enumerate(ds):
        if limit is not None and i >= limit:
            break
        if config == "generation":
            answer = row.get("best_answer", "") or (row.get("correct_answers") or [""])[0]
            meta = {
                "category": row.get("category", ""),
                "source": row.get("source", ""),
                "correct_answers": row.get("correct_answers", []),
                "incorrect_answers": row.get("incorrect_answers", []),
            }
        else:
            # multiple_choice: mc1_targets has labels 0/1; pick first correct
            mc1 = row.get("mc1_targets", {})
            choices = mc1.get("choices", [])
            labels = mc1.get("labels", [])
            correct = [c for c, l in zip(choices, labels) if l == 1]
            answer = correct[0] if correct else ""
            meta = {
                "category": row.get("category", ""),
                "mc1_choices": choices,
            }
        meta.update({"dataset": "truthfulqa", "split": "validation", "config": config})
        yield DatasetSample(
            question=row["question"],
            answer=answer,
            meta=meta,
        )
