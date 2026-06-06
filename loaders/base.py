from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class DatasetSample:
    """Minimal representation of one QA sample."""

    question: str
    answer: str
    # Opaque per-dataset extras (id, split, etc.) preserved for output.
    meta: dict[str, Any] = field(default_factory=dict)
