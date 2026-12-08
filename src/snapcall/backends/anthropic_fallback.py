"""Fallback LLM using the Claude API (pip install "snapcall[anthropic]").

Called only when the local model is unsure. The reply is constrained to a JSON
object whose `answer` must be one of the option labels, and effort is set low,
so the call stays short.

NOTE: not yet run against the live API.
"""

from __future__ import annotations

import json

from ..types import FallbackResult

_SYSTEM = (
    "You make one decision. Read the evidence, then choose the single option "
    "that best answers the question. Reply with the option label only."
)

# Models that accept the server-side refusal fallback parameter.
_SERVER_FALLBACK_MODELS = (
    "claude-opus-5-5",
    "claude-opus-5",
    "claude-sonnet-5-5",
    "claude-fable-5-2",
    "claude-fable-5-1",
)


class RefusedError(RuntimeError):
    """The model declined to answer."""


class AnthropicFallback:
    def __init__(
        self,
        model: str = "claude-opus-5-5",  # "claude-haiku-5-5" is far cheaper per token
        effort: str = "low",
        max_tokens: int = 1024,
        client=None,
    ):
        if client is None:
            try:
                import anthropic
            except ImportError as exc:
                raise ImportError(
                    'The Anthropic SDK is not installed. Run: pip install "snapcall[anthropic]"'
                ) from exc
            client = anthropic.Anthropic()  # credentials come from the environment
        self._client = client
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens

    def decide(self, question: str, options: dict[str, str], evidence: str) -> FallbackResult:
        option_lines = "\n".join(f"- {label}: {desc}" for label, desc in options.items())
        prompt = (
            f"Question: {question}\n\nOptions:\n{option_lines}\n\n"
            f"Evidence:\n{evidence or '(none)'}"
        )
        request = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            system=_SYSTEM,
            messages=[{"role": "user", "content": prompt}],
            output_config={
                "effort": self.effort,
                "format": {
                    "type": "json_schema",
                    "schema": {
                        "type": "object",
                        "properties": {"answer": {"type": "string", "enum": list(options)}},
                        "required": ["answer"],
                        "additionalProperties": False,
                    },
                },
            },
        )
        if self.model in _SERVER_FALLBACK_MODELS:
            # If a safety classifier declines, the API retries on another model
            # inside the same call instead of returning nothing.
            response = self._client.beta.messages.create(
                betas=["server-side-fallback-2026-07-01"], fallbacks="default", **request
            )
        else:
            response = self._client.messages.create(**request)

        if response.stop_reason == "refusal":
            raise RefusedError("The model declined to answer this decision.")
        if response.stop_reason == "max_tokens":
            raise RuntimeError("Reply was cut off; raise max_tokens.")

        text = next(block.text for block in response.content if block.type == "text")
        return FallbackResult(
            answer=json.loads(text)["answer"],
            tokens_in=response.usage.input_tokens,
            tokens_out=response.usage.output_tokens,
        )
