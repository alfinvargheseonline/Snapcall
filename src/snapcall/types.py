from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping, Protocol, Sequence, Union

# Options are either a list of labels, or a mapping of label -> description.
Options = Union[Sequence[str], Mapping[str, str]]


def normalize_options(options: Options) -> dict[str, str]:
    """Return options as an ordered {label: description} dict."""
    if isinstance(options, Mapping):
        result = {str(k): str(v) for k, v in options.items()}
    else:
        result = {str(label): str(label) for label in options}
    if len(result) < 2:
        raise ValueError("A decision needs at least two distinct options.")
    return result


@dataclass(frozen=True)
class ModelResult:
    """What a local decision model returns."""

    answer: str
    confidence: float | None = None
    # True when the model itself says a human or a bigger model should check.
    needs_review: bool = False


@dataclass(frozen=True)
class FallbackResult:
    """What the fallback LLM returns."""

    answer: str
    tokens_in: int = 0
    tokens_out: int = 0


@dataclass(frozen=True)
class Decision:
    answer: str
    source: str  # "rule" | "cache" | "model" | "llm"
    ms: float
    confidence: float | None = None
    needs_review: bool = False
    tokens_in: int = 0
    tokens_out: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


class ModelBackend(Protocol):
    def predict(self, question: str, options: dict[str, str], evidence: str) -> ModelResult: ...


class Fallback(Protocol):
    def decide(self, question: str, options: dict[str, str], evidence: str) -> FallbackResult: ...
