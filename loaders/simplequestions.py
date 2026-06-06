"""SimpleQuestions loader.

HuggingFace dataset: ``SimpleQuestions`` by ``EleutherAI``.

SimpleQuestions is a large-scale single-hop factoid QA dataset over Freebase.
Each sample has a natural-language question and a subject–relation–object
triple; we derive the answer text from the object label.

Splits: ``train``, ``valid``, ``test``.
"""

from __future__ import annotations

from typing import Iterable

from datasets import load_dataset  # type: ignore[import]

from .base import DatasetSample

# The HuggingFace identifier for the canonical SimpleQuestions dataset.
_HF_PATH = "SimpleQuestions"
_HF_NAME = "train"   # dataset has no config name; all splits are in one load


def load_simplequestions(
    split: str = "train",
    limit: int | None = None,
) -> Iterable[DatasetSample]:
    """Yield :class:`DatasetSample` objects from SimpleQuestions.

    The ``answer`` field is set to the Freebase object label (the entity that
    answers the question).

    Parameters
    ----------
    split:
        ``"train"``, ``"valid"``, or ``"test"``.
    limit:
        If given, stop after this many samples.
    """
    ds = load_dataset("SimpleQuestions", split=split, trust_remote_code=True)
    for i, row in enumerate(ds):
        if limit is not None and i >= limit:
            break
        # Field names: 'question', 'obj', 'subj', 'rel', 'obj_uri', ...
        # The answer is the Freebase object (entity label).
        answer = row.get("obj", "") or row.get("object", "")
        yield DatasetSample(
            question=row["question"],
            answer=answer,
            meta={
                "subj": row.get("subj", ""),
                "rel": row.get("rel", ""),
                "obj": answer,
                "dataset": "simplequestions",
                "split": split,
            },
        )
