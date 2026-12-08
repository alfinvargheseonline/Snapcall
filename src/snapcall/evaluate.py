"""Measure a local decision model on your own labelled examples.

Each line of the input file is a JSON object:
    {"question": "...", "options": ["yes", "no"], "evidence": "...", "expected": "yes"}

Run this before trusting a model: it tells you how often the model is right
and how many decisions it could take off the LLM at a given threshold.
"""

from __future__ import annotations

import json
import time
from typing import Iterable

from .types import ModelBackend, normalize_options


def load_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def evaluate(model: ModelBackend, rows: Iterable[dict], threshold: float = 0.8) -> dict:
    total = correct = accepted = accepted_correct = 0
    elapsed = 0.0
    for row in rows:
        options = normalize_options(row["options"])
        start = time.perf_counter()
        result = model.predict(row["question"], options, row.get("evidence", ""))
        elapsed += time.perf_counter() - start

        total += 1
        right = result.answer == row["expected"]
        correct += right
        sure = not result.needs_review and (
            result.confidence is None or result.confidence >= threshold
        )
        if sure:
            accepted += 1
            accepted_correct += right

    if total == 0:
        raise ValueError("No examples to evaluate.")
    return {
        "examples": total,
        "threshold": threshold,
        # How often the model is right when every answer is taken as is.
        "accuracy_all": round(correct / total, 4),
        # Share of decisions the model would keep (the rest go to the LLM).
        "accepted_rate": round(accepted / total, 4),
        # How often the kept answers are right. This is the number that matters.
        "accuracy_accepted": round(accepted_correct / accepted, 4) if accepted else None,
        "avg_ms": round(elapsed / total * 1000, 2),
    }
