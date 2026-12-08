"""Local decision model backend using Laya (pip install "snapcall[laya]").

NOTE: written from the Laya model card (huggingface.co/convaiinnovations/laya)
and not yet run against the real package. The card is inconsistent about where
`confidence` and `route` sit in the result, so `_read` looks in both places.
Verify on a machine that can load the model before relying on it.

Points taken from the model card:
- The base checkpoints are close to chance on typed decisions without
  fine-tuning; the "typed-decisions" checkpoint is fine-tuned on four workflows.
  Measure accuracy on your own data (see `snapcall eval`).
- The model ships over-confident, and the card advises gating on `route`
  ("auto" or "review") rather than on the confidence number.
- Yes/no ("noul") questions can follow the label text instead of the evidence,
  so every question is sent as a "choice" question here.
- Options share a small token budget; accuracy drops with many options.
"""

from __future__ import annotations

import os

from ..types import ModelResult

_QUESTION = "q"


class LayaBackend:
    def __init__(
        self,
        repo: str = "convaiinnovations/laya",
        subfolder: str | None = None,  # e.g. "multilingual" or "typed-decisions"
    ):
        # The model card says laya.load() can hang on transformers' TensorFlow probe.
        os.environ.setdefault("USE_TF", "0")
        try:
            import laya
        except ImportError as exc:
            raise ImportError('Laya is not installed. Run: pip install "snapcall[laya]"') from exc
        self._agent = laya.load(repo, subfolder=subfolder) if subfolder else laya.load(repo)

    def predict(self, question: str, options: dict[str, str], evidence: str) -> ModelResult:
        questions = {
            _QUESTION: {"type": "choice", "instructions": question, "criteria": dict(options)}
        }
        result = self._agent.predict(evidence, questions)
        return _read(result)


def _read(result: dict) -> ModelResult:
    """Turn a Laya result dict into a ModelResult."""
    answer = result["answers"][_QUESTION]

    def field(name):
        value = answer.get(name)
        return result.get(name) if value is None else value

    confidence = field("confidence")
    needs_review = field("route") == "review" or bool(field("abstain"))
    return ModelResult(
        answer=str(answer["choice"]),
        confidence=float(confidence) if isinstance(confidence, (int, float)) else None,
        needs_review=needs_review,
    )
