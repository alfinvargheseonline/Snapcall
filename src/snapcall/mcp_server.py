"""MCP server exposing `decide` as a tool (pip install "snapcall[mcp,laya,anthropic]").

Lets MCP clients such as Claude Code, Claude Desktop or Cursor hand a
classification or routing decision to snapcall instead of reasoning about it.

Settings come from environment variables:
    SNAPCALL_DB         cache/log file (default snapcall.db)
    SNAPCALL_MODEL      "laya" (default) or "none"
    SNAPCALL_LAYA_SUBFOLDER  e.g. "typed-decisions"
    SNAPCALL_FALLBACK   "anthropic" (default) or "none"
    SNAPCALL_LLM_MODEL  fallback model id
    SNAPCALL_THRESHOLD  default 0.8

NOTE: not yet run against a real MCP client.
"""

from __future__ import annotations

import os

from .cache import Cache
from .cli import _build_fallback, _build_model
from .decider import Decider


def build_decider() -> Decider:
    env = os.environ.get
    return Decider(
        model=_build_model(env("SNAPCALL_MODEL", "laya"), env("SNAPCALL_LAYA_SUBFOLDER")),
        fallback=_build_fallback(env("SNAPCALL_FALLBACK", "anthropic"), env("SNAPCALL_LLM_MODEL")),
        cache=Cache(env("SNAPCALL_DB", "snapcall.db")),
        threshold=float(env("SNAPCALL_THRESHOLD", "0.8")),
    )


def main() -> None:
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:
        raise ImportError('The MCP SDK is not installed. Run: pip install "snapcall[mcp]"') from exc

    server = FastMCP("snapcall")
    decider = build_decider()

    @server.tool()
    def decide(question: str, options: list[str], evidence: str = "") -> dict:
        """Pick one of `options` as the answer to `question`, given `evidence`.

        Use for yes/no checks, classification and routing. Returns the chosen
        option, which layer answered (rule, cache, model or llm), a confidence
        when available, and `needs_review` when the answer should be checked.
        """
        return decider.decide(question, options, evidence).to_dict()

    @server.tool()
    def savings_report() -> dict:
        """Show how many decisions were answered without calling the LLM."""
        return decider.cache.report()

    server.run()


if __name__ == "__main__":
    main()
