from __future__ import annotations

import time

from .cache import Cache, make_key
from .rules import AnyRule, first_match
from .types import Decision, Fallback, ModelBackend, Options, normalize_options


class NoAnswerError(RuntimeError):
    """No layer could answer: no rule matched and no model or fallback is set."""


class Decider:
    """Answer a decision with the cheapest layer that can.

    Order: rules -> cache -> local decision model -> fallback LLM.

    The local model's answer is accepted when it does not ask for review and
    its confidence (if it reports one) is at least `threshold`. Otherwise the
    fallback LLM decides. With no fallback configured, the model's unsure
    answer is returned with `needs_review=True` instead of being hidden.
    """

    def __init__(
        self,
        model: ModelBackend | None = None,
        fallback: Fallback | None = None,
        rules: list[AnyRule] | None = None,
        cache: Cache | None = None,
        threshold: float = 0.8,
    ):
        self.model = model
        self.fallback = fallback
        self.rules = list(rules or [])
        self.cache = cache
        self.threshold = threshold

    def decide(self, question: str, options: Options, evidence: str = "") -> Decision:
        start = time.perf_counter()
        opts = normalize_options(options)

        def finish(answer, source, confidence=None, needs_review=False, tokens_in=0, tokens_out=0):
            ms = round((time.perf_counter() - start) * 1000, 3)
            if self.cache is not None:
                self.cache.record(source, ms, needs_review, tokens_in, tokens_out)
            return Decision(answer, source, ms, confidence, needs_review, tokens_in, tokens_out)

        answer = first_match(self.rules, question, opts, evidence)
        if answer is not None:
            return finish(answer, "rule")

        key = make_key(question, opts, evidence)
        if self.cache is not None:
            hit = self.cache.get(key)
            if hit is not None and hit[0] in opts:
                return finish(hit[0], "cache", confidence=hit[1])

        unsure = None
        if self.model is not None:
            result = self.model.predict(question, opts, evidence)
            valid = result.answer in opts
            sure = (
                valid
                and not result.needs_review
                and (result.confidence is None or result.confidence >= self.threshold)
            )
            if sure:
                if self.cache is not None:
                    self.cache.put(key, result.answer, result.confidence)
                return finish(result.answer, "model", confidence=result.confidence)
            if valid:
                unsure = result

        if self.fallback is not None:
            fb = self.fallback.decide(question, opts, evidence)
            if fb.answer not in opts:
                raise NoAnswerError(f"Fallback returned {fb.answer!r}, which is not one of the options.")
            if self.cache is not None:
                self.cache.put(key, fb.answer, None)
            return finish(fb.answer, "llm", tokens_in=fb.tokens_in, tokens_out=fb.tokens_out)

        if unsure is not None:
            # Not cached: an unsure answer should be re-checked next time.
            return finish(unsure.answer, "model", confidence=unsure.confidence, needs_review=True)

        raise NoAnswerError("No rule matched and no model or fallback is configured.")
