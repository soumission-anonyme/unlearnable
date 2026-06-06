"""HotpotQA loader.

HuggingFace dataset: ``hotpot_qa`` (config ``distractor`` or ``fullwiki``).

Splits: ``train``, ``validation``.  There is no public test split with answers.

Each sample has a multi-hop question and a short string answer.
"""

from __future__ import annotations

from typing import Iterable

from datasets import load_dataset  # type: ignore[import]

from .base import DatasetSample


def load_hotpotqa(
    split: str = "train",
    config: str = "distractor",
    limit: int | None = None,
) -> Iterable[DatasetSample]:
    """Yield :class:`DatasetSample` objects from HotpotQA.

    Parameters
    ----------
    split:
        ``"train"`` or ``"validation"``.
    config:
        ``"distractor"`` (default) or ``"fullwiki"``.
    limit:
        If given, stop after this many samples.
    """
    ds = load_dataset("hotpot_qa", config, split=split, trust_remote_code=True)
    for i, row in enumerate(ds):
        if limit is not None and i >= limit:
            break
        yield DatasetSample(
            question=row["question"],
            answer=row["answer"],
            meta={
                "id": row["id"],
                "type": row["type"],
                "level": row["level"],
                "dataset": "hotpotqa",
                "split": split,
                "config": config,
            },
        )
