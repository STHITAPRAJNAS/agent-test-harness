"""
Tool trajectory evaluator.

Checks that the agent called the right tools, with the right arguments,
in the expected order. Supports four match modes:

* ``exact``    – tool list must match reference exactly (names + order + args)
* ``in_order`` – reference tools must appear in order (extras allowed)
* ``any_order``– same tools must be called, order doesn't matter
* ``subset``   – actual calls must be a superset of reference calls
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from harness.evaluators.base import BaseEvaluator, MetricScore

if TYPE_CHECKING:
    from harness.core.models import EvalCase, ExpectedTurn, ExpectedToolUse, ToolCall, TurnOutput


class TrajectoryEvaluator(BaseEvaluator):
    """Deterministic tool trajectory evaluator."""

    def __init__(
        self,
        threshold: float = 1.0,
        match_mode: Literal["exact", "in_order", "any_order", "subset"] = "in_order",
    ) -> None:
        self.threshold = threshold
        self.match_mode = match_mode

    @property
    def name(self) -> str:
        return "tool_trajectory"

    async def evaluate_turn(
        self,
        turn_index: int,
        actual: "TurnOutput",
        expected: "ExpectedTurn | None",
        case: "EvalCase",
    ) -> list[MetricScore]:
        # If no expected tool uses defined, skip (score = 1.0)
        if expected is None or not expected.tool_uses:
            return [
                MetricScore(
                    name=self.name,
                    value=1.0,
                    threshold=self.threshold,
                    reasoning="No expected tool uses defined; skipping trajectory check.",
                )
            ]

        score, reasoning = self._score(actual.tool_calls, expected.tool_uses)
        return [
            MetricScore(
                name=self.name,
                value=score,
                threshold=self.threshold,
                reasoning=reasoning,
            )
        ]

    def _score(
        self,
        actual_calls: list["ToolCall"],
        expected_uses: list["ExpectedToolUse"],
    ) -> tuple[float, str]:
        actual_names = [tc.name for tc in actual_calls]
        expected_names = [eu.name for eu in expected_uses]

        if self.match_mode == "exact":
            return self._score_exact(actual_calls, expected_uses)
        elif self.match_mode == "in_order":
            return self._score_in_order(actual_calls, expected_uses)
        elif self.match_mode == "any_order":
            return self._score_any_order(actual_names, expected_names)
        elif self.match_mode == "subset":
            return self._score_subset(actual_names, expected_names)
        else:
            return 0.0, f"Unknown match_mode: {self.match_mode}"

    def _score_exact(
        self,
        actual: list["ToolCall"],
        expected: list["ExpectedToolUse"],
    ) -> tuple[float, str]:
        if len(actual) != len(expected):
            return (
                0.0,
                f"Length mismatch: expected {len(expected)} calls, got {len(actual)}. "
                f"Expected={[e.name for e in expected]}, Actual={[a.name for a in actual]}",
            )
        matched = 0
        details = []
        for i, (act, exp) in enumerate(zip(actual, expected)):
            ok, reason = _match_tool(act, exp)
            if ok:
                matched += 1
            details.append(f"[{i}] {reason}")
        score = matched / len(expected)
        return score, " | ".join(details)

    def _score_in_order(
        self,
        actual: list["ToolCall"],
        expected: list["ExpectedToolUse"],
    ) -> tuple[float, str]:
        """All expected tools must appear in actual, in order (extras allowed)."""
        exp_idx = 0
        matched_positions = []
        for act in actual:
            if exp_idx < len(expected):
                ok, _ = _match_tool(act, expected[exp_idx])
                if ok:
                    matched_positions.append(act.name)
                    exp_idx += 1

        matched = exp_idx  # how many expected tools were found in order
        total = len(expected)
        score = matched / total if total else 1.0
        reasoning = (
            f"Matched {matched}/{total} expected tools in order. "
            f"Matched sequence: {matched_positions}"
        )
        return score, reasoning

    def _score_any_order(
        self, actual_names: list[str], expected_names: list[str]
    ) -> tuple[float, str]:
        remaining = list(actual_names)
        matched = 0
        missing = []
        for exp in expected_names:
            if exp in remaining:
                remaining.remove(exp)
                matched += 1
            else:
                missing.append(exp)
        total = len(expected_names)
        score = matched / total if total else 1.0
        return score, f"Matched {matched}/{total}. Missing: {missing}"

    def _score_subset(
        self, actual_names: list[str], expected_names: list[str]
    ) -> tuple[float, str]:
        """Actual calls must be a superset of expected (extras fine, order fine)."""
        actual_set = set(actual_names)
        covered = [e for e in expected_names if e in actual_set]
        missing = [e for e in expected_names if e not in actual_set]
        total = len(expected_names)
        score = len(covered) / total if total else 1.0
        return score, f"Covered {len(covered)}/{total}. Missing: {missing}"


def _match_tool(
    actual: "ToolCall",
    expected: "ExpectedToolUse",
) -> tuple[bool, str]:
    """Check a single tool call against an expected tool use."""
    if actual.name != expected.name:
        return False, f"Name mismatch: expected '{expected.name}', got '{actual.name}'"

    if expected.match_mode == "name_only" or expected.args is None:
        return True, f"'{actual.name}' matched (name only)"

    if expected.match_mode == "exact":
        if actual.args == expected.args:
            return True, f"'{actual.name}' args matched exactly"
        return False, f"'{actual.name}' args mismatch: expected {expected.args}, got {actual.args}"

    if expected.match_mode == "subset":
        # expected.args must be a subset of actual.args
        for k, v in (expected.args or {}).items():
            if actual.args.get(k) != v:
                return False, f"'{actual.name}' arg '{k}': expected {v!r}, got {actual.args.get(k)!r}"
        return True, f"'{actual.name}' args subset matched"

    return True, f"'{actual.name}' matched"
