"""
Response similarity evaluator.

Compares the agent's final response against the reference answer using
lexical (ROUGE) or semantic (sentence-transformer cosine) similarity.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Literal

from harness.evaluators.base import BaseEvaluator, MetricScore

if TYPE_CHECKING:
    from harness.core.models import EvalCase, ExpectedTurn, TurnOutput

logger = logging.getLogger(__name__)


class ResponseSimilarityEvaluator(BaseEvaluator):
    """
    Lexical / semantic similarity between agent response and reference.

    Supports:
    * ``rouge1``   – unigram F1 overlap (fast, cheap)
    * ``rouge2``   – bigram F1 overlap
    * ``rougeL``   – longest common subsequence F1
    * ``semantic`` – cosine similarity via sentence-transformers (slower)
    """

    def __init__(
        self,
        threshold: float = 0.7,
        metric: Literal["rouge1", "rouge2", "rougeL", "semantic"] = "rouge1",
        semantic_model: str = "all-MiniLM-L6-v2",
    ) -> None:
        self.threshold = threshold
        self.metric = metric
        self.semantic_model_name = semantic_model
        self._semantic_model = None  # lazy-loaded

    @property
    def name(self) -> str:
        return f"response_similarity_{self.metric}"

    async def evaluate_turn(
        self,
        turn_index: int,
        actual: "TurnOutput",
        expected: "ExpectedTurn | None",
        case: "EvalCase",
    ) -> list[MetricScore]:
        if expected is None or expected.final_response is None:
            return [
                MetricScore(
                    name=self.name,
                    value=1.0,
                    threshold=self.threshold,
                    reasoning="No reference response; skipping similarity check.",
                )
            ]

        reference = expected.final_response.text
        candidate = actual.final_response.text if actual.final_response else ""

        if not candidate:
            return [
                MetricScore(
                    name=self.name,
                    value=0.0,
                    threshold=self.threshold,
                    reasoning="Agent produced no response.",
                )
            ]

        if self.metric.startswith("rouge"):
            score, reasoning = self._rouge_score(candidate, reference)
        else:
            score, reasoning = self._semantic_score(candidate, reference)

        return [
            MetricScore(
                name=self.name,
                value=score,
                threshold=self.threshold,
                reasoning=reasoning,
            )
        ]

    def _rouge_score(self, candidate: str, reference: str) -> tuple[float, str]:
        try:
            from rouge_score import rouge_scorer
        except ImportError:
            logger.warning("rouge-score not installed; returning 0.0")
            return 0.0, "rouge-score package not installed"

        metric_key = self.metric  # rouge1, rouge2, rougeL
        scorer = rouge_scorer.RougeScorer([metric_key], use_stemmer=True)
        scores = scorer.score(reference, candidate)
        f1 = scores[metric_key].fmeasure
        return f1, (
            f"{self.metric} F1={f1:.3f} "
            f"(P={scores[metric_key].precision:.3f}, R={scores[metric_key].recall:.3f})"
        )

    def _semantic_score(self, candidate: str, reference: str) -> tuple[float, str]:
        try:
            from sentence_transformers import SentenceTransformer
            from sentence_transformers.util import cos_sim
        except ImportError:
            logger.warning("sentence-transformers not installed; falling back to rouge1")
            return self._rouge_score(candidate, reference)

        if self._semantic_model is None:
            self._semantic_model = SentenceTransformer(self.semantic_model_name)

        embeddings = self._semantic_model.encode([candidate, reference], convert_to_tensor=True)
        similarity = float(cos_sim(embeddings[0], embeddings[1]))
        # Cosine similarity can be negative; clamp to [0, 1]
        score = max(0.0, similarity)
        return score, f"Semantic cosine similarity={score:.3f}"
