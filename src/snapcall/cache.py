from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time

_SCHEMA = """
CREATE TABLE IF NOT EXISTS cache (
    key TEXT PRIMARY KEY,
    answer TEXT NOT NULL,
    confidence REAL,
    created REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS log (
    ts REAL NOT NULL,
    source TEXT NOT NULL,
    ms REAL NOT NULL,
    needs_review INTEGER NOT NULL,
    tokens_in INTEGER NOT NULL,
    tokens_out INTEGER NOT NULL
);
"""


def make_key(question: str, options: dict[str, str], evidence: str) -> str:
    payload = json.dumps([question, sorted(options.items()), evidence], ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class Cache:
    """SQLite store for past answers and a usage log.

    Only a hash of the input is stored, never the question or evidence text,
    so sensitive evidence does not end up on disk.
    """

    def __init__(self, path: str = "snapcall.db"):
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.executescript(_SCHEMA)

    def get(self, key: str) -> tuple[str, float | None] | None:
        with self._lock:
            row = self._db.execute(
                "SELECT answer, confidence FROM cache WHERE key = ?", (key,)
            ).fetchone()
        return (row[0], row[1]) if row else None

    def put(self, key: str, answer: str, confidence: float | None) -> None:
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO cache VALUES (?, ?, ?, ?)",
                (key, answer, confidence, time.time()),
            )
            self._db.commit()

    def clear(self) -> None:
        with self._lock:
            self._db.execute("DELETE FROM cache")
            self._db.commit()

    def record(self, source: str, ms: float, needs_review: bool, tokens_in: int, tokens_out: int) -> None:
        with self._lock:
            self._db.execute(
                "INSERT INTO log VALUES (?, ?, ?, ?, ?, ?)",
                (time.time(), source, ms, int(needs_review), tokens_in, tokens_out),
            )
            self._db.commit()

    def report(self) -> dict:
        """Summarise how many decisions each layer handled and what the LLM cost."""
        with self._lock:
            rows = self._db.execute(
                "SELECT source, COUNT(*), AVG(ms), SUM(tokens_in), SUM(tokens_out), "
                "SUM(needs_review) FROM log GROUP BY source"
            ).fetchall()
        by_source = {
            source: {
                "count": count,
                "avg_ms": round(avg_ms, 2),
                "tokens_in": tokens_in,
                "tokens_out": tokens_out,
                "needs_review": needs_review,
            }
            for source, count, avg_ms, tokens_in, tokens_out, needs_review in rows
        }
        total = sum(s["count"] for s in by_source.values())
        llm = by_source.get("llm", {"count": 0, "tokens_in": 0, "tokens_out": 0})
        skipped = total - llm["count"]
        report = {
            "total": total,
            "by_source": by_source,
            "llm_calls": llm["count"],
            "llm_calls_skipped": skipped,
            "llm_skip_rate": round(skipped / total, 4) if total else 0.0,
            "llm_tokens_spent": llm["tokens_in"] + llm["tokens_out"],
        }
        if llm["count"]:
            # Estimate: each skipped call would have cost what an average LLM call cost.
            per_call = report["llm_tokens_spent"] / llm["count"]
            report["llm_tokens_avoided_estimate"] = round(per_call * skipped)
        return report

    def close(self) -> None:
        self._db.close()
