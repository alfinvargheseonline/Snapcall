# Snapcall

Fast, cheap decisions for AI apps. Most decisions an app sends to a large LLM
are yes/no checks, classification or routing. Snapcall answers them with the
cheapest layer that can, and calls the LLM only when the cheaper layers are
unsure.

| Layer | What it does | Cost |
|---|---|---|
| 1. Rules | Your own regex rules or Python functions | Free, instant |
| 2. Cache | Returns the stored answer for an input seen before | Free, instant |
| 3. Local decision model | A small model such as [Laya](https://huggingface.co/convaiinnovations/laya) picks an option | No API tokens |
| 4. LLM fallback | Asked only when the local model is unsure | Normal API cost |

## Status

Early version. The core (rules, cache, routing, report, evaluation) is covered
by tests that use fake models. The Laya backend, the Claude fallback and the
MCP server were written from their documentation and **have not been run
against the real model, API or an MCP client yet**.

## Install

The core has no dependencies. Add only the parts you use:

```
pip install "snapcall[laya]"        # local decision model
pip install "snapcall[anthropic]"   # Claude as the fallback LLM
pip install "snapcall[mcp]"         # MCP server
```

## Use

```python
from snapcall import Cache, Decider, Rule
from snapcall.backends.laya import LayaBackend
from snapcall.backends.anthropic_fallback import AnthropicFallback

decider = Decider(
    rules=[Rule("yes", r"\brefund\b", question="Is the customer asking for a refund?")],
    model=LayaBackend(subfolder="typed-decisions"),
    fallback=AnthropicFallback(),
    cache=Cache("snapcall.db"),
    threshold=0.8,
)

decision = decider.decide(
    "Which team should handle this ticket?",
    {"billing": "payments and invoices", "technical": "errors and outages"},
    evidence="The app crashes when I open settings.",
)
print(decision.answer, decision.source, decision.ms)
```

`decision.source` is `rule`, `cache`, `model` or `llm`. Options can be a list of
labels or a dict of label to description.

The local model's answer is kept when the model does not ask for review and its
confidence, if it reports one, is at least `threshold`. With no fallback set, an
unsure answer is still returned but with `needs_review=True`.

Any object with a `predict(question, options, evidence)` method works as a
model, and any object with a `decide(question, options, evidence)` method works
as a fallback, so other models and LLM providers can be plugged in.

## Measure before you trust it

Do this first. Laya's model card says its base checkpoints are close to chance
on typed decisions without fine-tuning, and that its confidence scores are
over-confident out of the box. Put 50 to 100 of your own labelled examples in a
`.jsonl` file (see `examples/sample.jsonl`) and run:

```
snapcall eval my_examples.jsonl --laya-subfolder typed-decisions
```

- `accuracy_accepted` is how often the answers the model keeps are right.
- `accepted_rate` is the share of decisions that would skip the LLM.

If `accuracy_accepted` is too low for your use, raise the threshold, fine-tune
the model on your data, or use a small LLM as the model layer instead.

## See the savings

```
snapcall report
```

Shows how many decisions each layer handled, the share that skipped the LLM,
tokens spent on the LLM, and an estimate of tokens avoided.

## Command line

```
snapcall decide "Is this spam?" --options yes,no --evidence "WIN A FREE PHONE"
```

Use `--model none` or `--fallback none` to switch a layer off.

## MCP server

```
snapcall-mcp
```

Exposes `decide` and `savings_report` as tools to MCP clients such as Claude
Code, Claude Desktop and Cursor. Settings are environment variables listed at
the top of `src/snapcall/mcp_server.py`.

A plugin cannot make the host AI itself reason faster. The savings come from
decisions that are handed to `decide` instead of being reasoned about.

## Privacy

The cache and log store a hash of each input and the chosen answer. Question and
evidence text are never written to disk. Evidence is sent to the fallback LLM
when that layer is used.

## Tests

```
python -m pytest
```

## Licence

Apache-2.0. Add the standard `LICENSE` file from
https://www.apache.org/licenses/LICENSE-2.0.txt before publishing.
