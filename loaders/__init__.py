from .base import DatasetSample
from .hotpotqa import load_hotpotqa
from .truthfulqa import load_truthfulqa
from .simplequestions import load_simplequestions
from .freshqa import load_freshqa

__all__ = [
    "DatasetSample",
    "load_hotpotqa",
    "load_truthfulqa",
    "load_simplequestions",
    "load_freshqa",
]
