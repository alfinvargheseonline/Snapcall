from __future__ import annotations

import argparse
import json
import sys

from .cache import Cache
from .decider import Decider, NoAnswerError
from .evaluate import evaluate, load_jsonl


def _build_model(name: str, subfolder: str | None):
    if name == "none":
        return None
    from .backends.laya import LayaBackend

    return LayaBackend(subfolder=subfolder)


def _build_fallback(name: str, llm_model: str | None):
    if name == "none":
        return None
    from .backends.anthropic_fallback import AnthropicFallback

    return AnthropicFallback(model=llm_model) if llm_model else AnthropicFallback()


def _add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", choices=["laya", "none"], default="laya")
    parser.add_argument("--laya-subfolder", help='e.g. "typed-decisions" or "multilingual"')
    parser.add_argument("--threshold", type=float, default=0.8)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="snapcall")
    parser.add_argument("--db", default="snapcall.db", help="cache and log file")
    sub = parser.add_subparsers(dest="command", required=True)

    decide = sub.add_parser("decide", help="make one decision")
    decide.add_argument("question")
    decide.add_argument("--options", required=True, help="comma-separated labels, e.g. yes,no")
    decide.add_argument("--evidence", default="")
    decide.add_argument("--evidence-file")
    decide.add_argument("--fallback", choices=["anthropic", "none"], default="anthropic")
    decide.add_argument("--llm-model", help="fallback model id")
    _add_model_args(decide)

    sub.add_parser("report", help="show how many decisions skipped the LLM")

    ev = sub.add_parser("eval", help="measure the local model on a labelled .jsonl file")
    ev.add_argument("file")
    _add_model_args(ev)

    args = parser.parse_args(argv)
    try:
        return _run(parser, args)
    except (NoAnswerError, ImportError) as exc:
        print(f"snapcall: {exc}", file=sys.stderr)
        return 1


def _run(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    if args.command == "report":
        print(json.dumps(Cache(args.db).report(), indent=2))
        return 0

    if args.command == "eval":
        model = _build_model(args.model, args.laya_subfolder)
        if model is None:
            parser.error("eval needs a model")
        print(json.dumps(evaluate(model, load_jsonl(args.file), args.threshold), indent=2))
        return 0

    evidence = args.evidence
    if args.evidence_file:
        with open(args.evidence_file, encoding="utf-8") as handle:
            evidence = handle.read()
    decider = Decider(
        model=_build_model(args.model, args.laya_subfolder),
        fallback=_build_fallback(args.fallback, args.llm_model),
        cache=Cache(args.db),
        threshold=args.threshold,
    )
    options = [o.strip() for o in args.options.split(",") if o.strip()]
    print(json.dumps(decider.decide(args.question, options, evidence).to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
