"""Tests use fake models, so they need no downloads, GPU or API key."""

import json
import types

import pytest

from snapcall import Cache, Decider, FallbackResult, ModelResult, NoAnswerError, Rule
from snapcall.backends.anthropic_fallback import AnthropicFallback, RefusedError
from snapcall.backends.laya import _read
from snapcall.cli import main
from snapcall.evaluate import evaluate

YES_NO = ["yes", "no"]


class FakeModel:
    def __init__(self, answer="yes", confidence=0.95, needs_review=False):
        self.result = ModelResult(answer, confidence, needs_review)
        self.calls = 0

    def predict(self, question, options, evidence):
        self.calls += 1
        return self.result


class FakeFallback:
    def __init__(self, answer="no"):
        self.answer = answer
        self.calls = 0

    def decide(self, question, options, evidence):
        self.calls += 1
        return FallbackResult(self.answer, tokens_in=100, tokens_out=5)


def test_rule_answers_before_model():
    model = FakeModel()
    decider = Decider(model=model, rules=[Rule("yes", r"\brefund\b")])
    decision = decider.decide("Is this a refund request?", YES_NO, "Please REFUND my order")
    assert (decision.answer, decision.source) == ("yes", "rule")
    assert model.calls == 0


def test_rule_ignored_when_answer_is_not_an_option():
    decider = Decider(model=FakeModel("no"), rules=[Rule("maybe", "refund")])
    assert decider.decide("q", YES_NO, "refund").source == "model"


def test_rule_limited_to_its_question():
    decider = Decider(model=FakeModel("no"), rules=[Rule("yes", "refund", question="other q")])
    assert decider.decide("q", YES_NO, "refund").source == "model"


def test_confident_model_answer_is_used_and_cached():
    model, fallback = FakeModel("yes", 0.95), FakeFallback()
    decider = Decider(model=model, fallback=fallback, cache=Cache(":memory:"))
    first = decider.decide("q", YES_NO, "text")
    second = decider.decide("q", YES_NO, "text")
    assert (first.source, second.source) == ("model", "cache")
    assert second.answer == "yes" and second.confidence == 0.95
    assert (model.calls, fallback.calls) == (1, 0)


def test_low_confidence_goes_to_fallback():
    fallback = FakeFallback("no")
    decider = Decider(model=FakeModel("yes", 0.5), fallback=fallback, threshold=0.8)
    decision = decider.decide("q", YES_NO, "text")
    assert (decision.answer, decision.source) == ("no", "llm")
    assert (decision.tokens_in, decision.tokens_out) == (100, 5)


def test_model_review_flag_goes_to_fallback_even_if_confident():
    decider = Decider(model=FakeModel("yes", 0.99, needs_review=True), fallback=FakeFallback("no"))
    assert decider.decide("q", YES_NO).source == "llm"


def test_invalid_model_answer_goes_to_fallback():
    decider = Decider(model=FakeModel("banana", 0.99), fallback=FakeFallback("no"))
    assert decider.decide("q", YES_NO).source == "llm"


def test_unsure_model_without_fallback_is_flagged_and_not_cached():
    model = FakeModel("yes", 0.5)
    decider = Decider(model=model, cache=Cache(":memory:"))
    first = decider.decide("q", YES_NO, "text")
    decider.decide("q", YES_NO, "text")
    assert first.needs_review and first.source == "model"
    assert model.calls == 2


def test_no_layers_raises():
    with pytest.raises(NoAnswerError):
        Decider().decide("q", YES_NO)


def test_invalid_fallback_answer_raises():
    with pytest.raises(NoAnswerError):
        Decider(fallback=FakeFallback("banana")).decide("q", YES_NO)


def test_needs_two_options():
    with pytest.raises(ValueError):
        Decider(model=FakeModel()).decide("q", ["yes"])


def test_option_descriptions_do_not_share_a_cache_entry():
    cache = Cache(":memory:")
    model = FakeModel("a")
    decider = Decider(model=model, cache=cache)
    decider.decide("q", {"a": "billing", "b": "technical"}, "text")
    decider.decide("q", {"a": "sales", "b": "technical"}, "text")
    assert model.calls == 2


def test_report_counts_skipped_llm_calls():
    cache = Cache(":memory:")
    decider = Decider(model=FakeModel("yes", 0.95), fallback=FakeFallback(), cache=cache)
    decider.decide("q", YES_NO, "a")
    decider.decide("q", YES_NO, "a")  # cache
    decider.model = FakeModel("yes", 0.1)
    decider.decide("q", YES_NO, "b")  # llm
    report = cache.report()
    assert report["total"] == 3
    assert report["llm_calls"] == 1 and report["llm_calls_skipped"] == 2
    assert report["llm_tokens_spent"] == 105
    assert report["llm_tokens_avoided_estimate"] == 210


def test_evaluate_reports_accuracy_of_accepted_answers():
    class Scripted:
        def __init__(self):
            self.results = iter(
                [ModelResult("yes", 0.9), ModelResult("yes", 0.9), ModelResult("no", 0.3)]
            )

        def predict(self, question, options, evidence):
            return next(self.results)

    rows = [
        {"question": "q", "options": YES_NO, "evidence": "a", "expected": "yes"},
        {"question": "q", "options": YES_NO, "evidence": "b", "expected": "no"},
        {"question": "q", "options": YES_NO, "evidence": "c", "expected": "no"},
    ]
    result = evaluate(Scripted(), rows, threshold=0.8)
    assert result["examples"] == 3
    assert result["accuracy_all"] == round(2 / 3, 4)
    assert result["accepted_rate"] == round(2 / 3, 4)
    assert result["accuracy_accepted"] == 0.5


def test_laya_result_reader_handles_both_field_locations():
    nested = {"answers": {"q": {"choice": "billing", "confidence": 0.94, "route": "auto"}}}
    assert _read(nested) == ModelResult("billing", 0.94, False)
    top_level = {"answers": {"q": {"choice": "billing"}}, "route": "review", "confidence": 0.4}
    assert _read(top_level) == ModelResult("billing", 0.4, True)
    assert _read({"answers": {"q": {"choice": "x", "abstain": True}}}).needs_review


def _fake_client(stop_reason="end_turn", answer="no"):
    """Stand-in for the Anthropic client that records the request it was sent."""
    sent = {}

    def create(**kwargs):
        sent.update(kwargs)
        return types.SimpleNamespace(
            stop_reason=stop_reason,
            content=[
                types.SimpleNamespace(type="thinking", thinking=""),
                types.SimpleNamespace(type="text", text=json.dumps({"answer": answer})),
            ],
            usage=types.SimpleNamespace(input_tokens=120, output_tokens=8),
        )

    messages = types.SimpleNamespace(create=create)
    client = types.SimpleNamespace(messages=messages, beta=types.SimpleNamespace(messages=messages))
    return client, sent


def test_anthropic_fallback_builds_constrained_request():
    client, sent = _fake_client()
    result = AnthropicFallback(client=client).decide("q", {"yes": "yes", "no": "no"}, "text")
    assert result == FallbackResult("no", 120, 8)
    schema = sent["output_config"]["format"]["schema"]
    assert schema["properties"]["answer"]["enum"] == ["yes", "no"]
    assert sent["output_config"]["effort"] == "low"
    assert sent["fallbacks"] == "default"
    assert "thinking" not in sent and "temperature" not in sent


def test_anthropic_fallback_skips_server_fallbacks_on_other_models():
    client, sent = _fake_client()
    AnthropicFallback(model="claude-haiku-5-5", client=client).decide("q", {"a": "a", "b": "b"}, "")
    assert "fallbacks" not in sent and "betas" not in sent


def test_anthropic_fallback_raises_on_refusal():
    client, _ = _fake_client(stop_reason="refusal")
    with pytest.raises(RefusedError):
        AnthropicFallback(client=client).decide("q", {"a": "a", "b": "b"}, "")


def test_cli_report_runs_on_empty_db(tmp_path, capsys):
    assert main(["--db", str(tmp_path / "t.db"), "report"]) == 0
    assert json.loads(capsys.readouterr().out)["total"] == 0
