"""FreshQA loader.

HuggingFace dataset: ``freshllms/freshqa``.

FreshQA contains time-sensitive factoid questions whose answers may change
over time.  Each row has a question, a ``answer`` field (the current correct
answer string), and metadata about the question's temporality and whether the
answer has changed.

Split: ``train`` (the dataset ships as a single split).
"""

from __future__ import annotations

from typing import Iterable

from datasets import load_dataset  # type: ignore[import]

from .base import DatasetSample


def load_freshqa(
    limit: int | None = None,
) -> Iterable[DatasetSample]:
    """Yield :class:`DatasetSample` objects from FreshQA.

    Parameters
    ----------
    limit:
        If given, stop after this many samples.
    """
    ds = load_dataset("freshllms/freshqa", split="train", trust_remote_code=True)
    for i, row in enumerate(ds):
        if limit is not None and i >= limit:
            break
        # Prefer 'answer'; fall back to 'new_answer' then 'old_answer'.
        answer = (
            row.get("answer")
            or row.get("new_answer")
            or row.get("old_answer")
            or ""
        )
        # Strip list wrapping if present.
        if isinstance(answer, list):
            answer = answer[0] if answer else ""
        yield DatasetSample(
            question=row["question"],
            answer=str(answer),
            meta={
                "answer_type": row.get("answer_type", ""),
                "question_type": row.get("question_type", ""),
                "question_status": row.get("question_status", ""),
                "dataset": "freshqa",
                "split": "train",
            },
        )
