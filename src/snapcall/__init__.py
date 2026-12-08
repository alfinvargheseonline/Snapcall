"""snapcall: answer decision questions with the cheapest layer that can."""

from .cache import Cache
from .decider import Decider, NoAnswerError
from .rules import Rule
from .types import Decision, FallbackResult, ModelResult

__all__ = [
    "Cache",
    "Decider",
    "Decision",
    "FallbackResult",
    "ModelResult",
    "NoAnswerError",
    "Rule",
]
__version__ = "0.1.0"
