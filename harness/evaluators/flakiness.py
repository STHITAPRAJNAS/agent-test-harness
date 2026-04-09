"""
Flakiness detection — classifies eval cases as flaky vs. reliably failing.

A **flaky** case is one that passes on some runs and fails on others.
A **reliably failing** case always fails (systematic issue, not noise).

This evaluator only produces meaningful output when ``runner.num_runs > 1``.
With a single run it emits a score of 1.0 (not enough data).

Metrics emitted
---------------
``flakiness``
    0.0 = not flaky (always passes or always fails consistently)
    1.0 = maximally flaky (50/50 pass/fail)
    Computed as: 1 - |2 * pass_rate - 1|  (peaks at 0.5 pass rate)

``pass_rate_across_runs``
    Fraction of runs that passed (0.0–1.0).

The evaluator also annotates the EvalResult metadata with:
  - ``is_flaky``  (bool) pass rate in (0, 1)
  - ``is_reliably_failing``  (bool) pass rate == 0
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from harness.evaluators.base import BaseEvaluator, MetricScore

if TYPE_CHECKING:
    from harness.core.models import EvalCase, ExpectedTurn, TurnOutput

logger = logging.getLogger(__name__)


class FlakinessEvaluator(BaseEvaluator):
    """
    Detect flaky cases across multiple runs.

    This evaluator looks at ``case.metadata["pass_rate_across_runs"]``
    which is populated by the runner when ``num_runs > 1``.  With a single
    run it conservatively returns a perfect score (1.0 — not flaky).

    Parameters
    ----------
    flakiness_threshold:
        Cases with a flakiness score above this value are flagged.
        Default 0.2 (20% variability).
    """

    def __init__(self, flakiness_threshold: float = 0.2) -> None:
        self.flakiness_threshold = flakiness_threshold

    @property
    def name(self) -> str:
        return "flakiness"

    async def evaluate_turn(
        self,
        turn_index: int,
        actual: "TurnOutput",
        expected: "ExpectedTurn | None",
        case: "EvalCase",
    ) -> list[MetricScore]:
        # Flakiness is a case-level metric — only compute on the first turn
        # to avoid duplicate entries in multi-turn conversations.
        if turn_index != 0:
            return []

        pass_rate = case.metadata.get("pass_rate_across_runs")

        # Not enough data (single run or runner hasn't populated yet)
        if pass_rate is None:
            return [
                MetricScore(
                    name="flakiness",
                    value=1.0,
                    passed=True,
                    metadata={"note": "single run — no flakiness data"},
                ),
                MetricScore(
                    name="pass_rate_across_runs",
                    value=1.0,
                    passed=True,
                    metadata={"note": "single run"},
                ),
            ]

        pass_rate = float(pass_rate)

        # Flakiness score: peaks at 1.0 when pass_rate = 0.5 (maximally uncertain)
        # Formula: 1 - |2 * p - 1|
        #   p=0.0 → 0.0  (reliably failing — not flaky)
        #   p=0.5 → 1.0  (maximally flaky)
        #   p=1.0 → 0.0  (reliably passing — not flaky)
        flakiness_score = 1.0 - abs(2 * pass_rate - 1)

        is_flaky = 0.0 < pass_rate < 1.0
        is_reliably_failing = pass_rate == 0.0
        passed = flakiness_score <= self.flakiness_threshold

        logger.debug(
            "Case %s — pass_rate=%.2f, flakiness=%.2f, flaky=%s",
            case.eval_id, pass_rate, flakiness_score, is_flaky,
        )

        return [
            MetricScore(
                name="flakiness",
                value=flakiness_score,
                passed=passed,
                threshold=self.flakiness_threshold,
                metadata={
                    "is_flaky": is_flaky,
                    "is_reliably_failing": is_reliably_failing,
                    "pass_rate": pass_rate,
                    "classification": (
                        "flaky" if is_flaky
                        else "reliably_passing" if pass_rate == 1.0
                        else "reliably_failing"
                    ),
                },
            ),
            MetricScore(
                name="pass_rate_across_runs",
                value=pass_rate,
                passed=pass_rate > 0,
                metadata={},
            ),
        ]
