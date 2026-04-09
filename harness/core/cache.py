"""
Evaluation result cache — skip re-evaluating unchanged cases.

LLM-judge calls are expensive (~$0.001–0.01 each).  When an eval case and its
agent response haven't changed, there is no reason to re-run the judge.

Cache key = SHA-256(eval_case_id + agent_response_text + evaluator_name +
                    judge_model + judge_provider)

Storage: flat JSON file in the output directory.  Thread-safe for concurrent
reads; writes are serialised via a lock.

Usage
-----
The cache is enabled automatically when ``runner.cache_evaluations: true`` is
set in ``harness.yaml``.  It can also be used standalone::

    cache = EvalCache(Path("eval-results/.eval-cache.json"))
    key   = cache.make_key(case, actual_turn, evaluator_name, judge_cfg)
    hit   = cache.get(key)
    if hit is None:
        scores = await evaluator.evaluate_turn(...)
        cache.put(key, scores)
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_CACHE_FILE = ".eval-cache.json"


class EvalCache:
    """
    Simple content-addressed cache for evaluator scores.

    Cache entries expire after ``ttl_hours`` (default: 168 = 7 days).
    Set to 0 to disable TTL.
    """

    def __init__(
        self,
        output_dir: Path,
        ttl_hours: float = 168.0,
        max_entries: int = 10_000,
    ) -> None:
        self.path = output_dir / _CACHE_FILE
        self.ttl_seconds = ttl_hours * 3600
        self.max_entries = max_entries
        self._data: dict[str, dict[str, Any]] = {}
        self._lock = asyncio.Lock()
        self._loaded = False
        self._hits = 0
        self._misses = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def get(self, key: str) -> list[dict[str, Any]] | None:
        await self._ensure_loaded()
        entry = self._data.get(key)
        if entry is None:
            self._misses += 1
            return None
        if self.ttl_seconds > 0:
            age = time.time() - entry.get("ts", 0)
            if age > self.ttl_seconds:
                async with self._lock:
                    self._data.pop(key, None)
                self._misses += 1
                return None
        self._hits += 1
        return entry["scores"]

    async def put(self, key: str, scores: list[dict[str, Any]]) -> None:
        await self._ensure_loaded()
        async with self._lock:
            self._data[key] = {"scores": scores, "ts": time.time()}
            # Evict oldest entries if over capacity
            if len(self._data) > self.max_entries:
                oldest = sorted(self._data, key=lambda k: self._data[k].get("ts", 0))
                for old_key in oldest[: len(self._data) - self.max_entries]:
                    del self._data[old_key]
            await self._save()

    @property
    def hit_rate(self) -> float:
        total = self._hits + self._misses
        return self._hits / total if total else 0.0

    @property
    def stats(self) -> dict[str, Any]:
        return {
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": self.hit_rate,
            "entries": len(self._data),
        }

    # ------------------------------------------------------------------
    # Key construction
    # ------------------------------------------------------------------

    @staticmethod
    def make_key(
        eval_case_id: str,
        response_text: str,
        evaluator_name: str,
        judge_model: str = "",
        judge_provider: str = "",
    ) -> str:
        blob = "|".join([
            eval_case_id,
            response_text,
            evaluator_name,
            judge_model,
            judge_provider,
        ])
        return hashlib.sha256(blob.encode()).hexdigest()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    async def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        async with self._lock:
            if self._loaded:
                return
            if self.path.exists():
                try:
                    self._data = json.loads(self.path.read_text(encoding="utf-8"))
                    logger.debug("Loaded %d cache entries from %s", len(self._data), self.path)
                except Exception as exc:
                    logger.warning("Cache load failed (%s); starting fresh.", exc)
                    self._data = {}
            self._loaded = True

    async def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(self._data, separators=(",", ":")), encoding="utf-8"
        )

    async def clear(self) -> None:
        async with self._lock:
            self._data.clear()
            if self.path.exists():
                self.path.unlink()
        self._loaded = False
        logger.info("Eval cache cleared")
