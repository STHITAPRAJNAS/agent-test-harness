"""Base evaluator interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from harness.core.models import (
        EvalCase,
        ExpectedTurn,
        MetricScore,
        TurnOutput,
    )

# Re-export for convenience
from harness.core.models import MetricScore  # noqa: E402


class BaseEvaluator(ABC):
    """
    All evaluators implement this interface.

    An evaluator scores a single turn (actual vs expected) and returns
    one or more MetricScore objects. Evaluators may be:

    * **Deterministic** – fast, cheap, no LLM calls (trajectory, ROUGE).
    * **LLM-judged** – slower, more flexible (quality, safety, hallucination).
    * **Custom** – any domain-specific logic you need.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique evaluator identifier used in config and reports."""

    @abstractmethod
    async def evaluate_turn(
        self,
        turn_index: int,
        actual: "TurnOutput",
        expected: "ExpectedTurn | None",
        case: "EvalCase",
    ) -> list["MetricScore"]:
        """
        Evaluate one conversational turn.

        Parameters
        ----------
        turn_index:
            0-based index of the turn within the conversation.
        actual:
            What the agent actually produced.
        expected:
            Reference data (may be None for open-ended evaluations).
        case:
            The full EvalCase, for access to session context and metadata.

        Returns
        -------
        list[MetricScore]
            One or more scores. Multiple scores are allowed so a single
            evaluator can report both overall and sub-dimension scores.
        """
