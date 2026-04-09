"""
A/B (model comparison) runner — evaluate two agent configurations on the same
dataset and produce a side-by-side comparison report.

Typical use-cases
-----------------
* Compare an old agent version against a new one before promoting to production.
* Evaluate different LLM backends (e.g. Gemini 2.0 Flash vs. Gemini 2.0 Pro).
* Measure the impact of a prompt change without running a full regression suite.

Usage (CLI)
-----------
    agent-eval ab-compare \
        --config-a harness.yaml \
        --config-b harness-new-model.yaml \
        --dataset examples/weather_agent/evals/weather_basic.test.json \
        --output-dir eval-results/ab/

Usage (programmatic)
--------------------
    from harness.core.ab_runner import ABRunner
    from harness.core.config import HarnessConfig
    from harness.core.models import EvalDataset

    cfg_a = HarnessConfig.from_file("harness-a.yaml")
    cfg_b = HarnessConfig.from_file("harness-b.yaml")

    runner = ABRunner(config_a=cfg_a, config_b=cfg_b, label_a="v1", label_b="v2")
    result = await runner.run(dataset)
    print(result.summary())
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from harness.core.config import HarnessConfig
from harness.core.models import EvalDataset, HarnessReport

logger = logging.getLogger(__name__)


@dataclass
class ABCaseResult:
    """Per-case comparison between variant A and variant B."""

    eval_case_id: str
    eval_case_name: str | None

    score_a: float
    score_b: float
    passed_a: bool
    passed_b: bool

    metric_scores_a: dict[str, float] = field(default_factory=dict)
    metric_scores_b: dict[str, float] = field(default_factory=dict)

    @property
    def delta(self) -> float:
        """score_b - score_a.  Positive = B is better."""
        return self.score_b - self.score_a

    @property
    def winner(self) -> str:
        """'A', 'B', or 'tie'."""
        if abs(self.delta) < 0.01:
            return "tie"
        return "B" if self.delta > 0 else "A"


@dataclass
class ABComparisonReport:
    """
    Aggregated A/B comparison result.

    Attributes
    ----------
    label_a, label_b:
        Human-readable names for variant A and B.
    run_id_a, run_id_b:
        Eval run IDs for traceability.
    cases:
        Per-case comparison rows.
    """

    label_a: str
    label_b: str
    run_id_a: str
    run_id_b: str
    cases: list[ABCaseResult] = field(default_factory=list)
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    # ------------------------------------------------------------------
    # Aggregate properties
    # ------------------------------------------------------------------

    @property
    def avg_score_a(self) -> float:
        if not self.cases:
            return 0.0
        return sum(c.score_a for c in self.cases) / len(self.cases)

    @property
    def avg_score_b(self) -> float:
        if not self.cases:
            return 0.0
        return sum(c.score_b for c in self.cases) / len(self.cases)

    @property
    def wins_a(self) -> int:
        return sum(1 for c in self.cases if c.winner == "A")

    @property
    def wins_b(self) -> int:
        return sum(1 for c in self.cases if c.winner == "B")

    @property
    def ties(self) -> int:
        return sum(1 for c in self.cases if c.winner == "tie")

    @property
    def overall_winner(self) -> str:
        if self.wins_b > self.wins_a:
            return self.label_b
        if self.wins_a > self.wins_b:
            return self.label_a
        return "tie"

    # ------------------------------------------------------------------
    # Output helpers
    # ------------------------------------------------------------------

    def summary(self) -> str:
        lines = [
            f"A/B Comparison: {self.label_a!r} vs {self.label_b!r}",
            f"  Cases evaluated : {len(self.cases)}",
            f"  {self.label_a} wins  : {self.wins_a}",
            f"  {self.label_b} wins  : {self.wins_b}",
            f"  Ties            : {self.ties}",
            f"  Avg score {self.label_a}: {self.avg_score_a:.3f}",
            f"  Avg score {self.label_b}: {self.avg_score_b:.3f}",
            f"  Overall winner  : {self.overall_winner}",
        ]
        regressions = [c for c in self.cases if c.winner == "A"]
        improvements = [c for c in self.cases if c.winner == "B"]
        if regressions:
            lines.append(f"\n  {self.label_b} WORSE than {self.label_a}:")
            for c in regressions:
                lines.append(
                    f"    ✗ {c.eval_case_id}: {c.score_a:.3f} → {c.score_b:.3f}"
                    f" ({c.delta:+.3f})"
                )
        if improvements:
            lines.append(f"\n  {self.label_b} BETTER than {self.label_a}:")
            for c in improvements:
                lines.append(
                    f"    ✓ {c.eval_case_id}: {c.score_a:.3f} → {c.score_b:.3f}"
                    f" ({c.delta:+.3f})"
                )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "label_a": self.label_a,
            "label_b": self.label_b,
            "run_id_a": self.run_id_a,
            "run_id_b": self.run_id_b,
            "created_at": self.created_at,
            "summary": {
                "avg_score_a": self.avg_score_a,
                "avg_score_b": self.avg_score_b,
                "wins_a": self.wins_a,
                "wins_b": self.wins_b,
                "ties": self.ties,
                "overall_winner": self.overall_winner,
            },
            "cases": [
                {
                    "eval_case_id": c.eval_case_id,
                    "eval_case_name": c.eval_case_name,
                    "score_a": c.score_a,
                    "score_b": c.score_b,
                    "delta": c.delta,
                    "winner": c.winner,
                    "metric_scores_a": c.metric_scores_a,
                    "metric_scores_b": c.metric_scores_b,
                }
                for c in self.cases
            ],
        }

    def save(self, output_dir: Path, filename: str = "ab-comparison.json") -> Path:
        output_dir.mkdir(parents=True, exist_ok=True)
        out = output_dir / filename
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        logger.info("A/B comparison report saved → %s", out)
        return out


class ABRunner:
    """
    Run the same dataset against two agent configurations and compare results.

    Parameters
    ----------
    config_a, config_b:
        HarnessConfig instances for variant A and B.
    label_a, label_b:
        Human-readable names shown in reports.
    """

    def __init__(
        self,
        config_a: HarnessConfig,
        config_b: HarnessConfig,
        label_a: str = "A",
        label_b: str = "B",
    ) -> None:
        self.config_a = config_a
        self.config_b = config_b
        self.label_a = label_a
        self.label_b = label_b

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def run(self, dataset: EvalDataset) -> ABComparisonReport:
        """Run both variants on *dataset* concurrently and compare."""
        from harness.core.runner import HarnessRunner

        runner_a = HarnessRunner(self.config_a)
        runner_b = HarnessRunner(self.config_b)

        logger.info(
            "Starting A/B run: '%s' vs '%s' on %d cases",
            self.label_a, self.label_b, len(dataset),
        )

        report_a, report_b = await asyncio.gather(
            runner_a.run(dataset),
            runner_b.run(dataset),
        )

        return self._compare(report_a, report_b)

    async def run_from_config(self) -> ABComparisonReport:
        """Use dataset sources declared in config_a's harness.yaml."""
        from harness.loaders.dataset import DatasetLoader
        from harness.core.models import EvalDataset as _DS

        ds_cfg = self.config_a.datasets
        all_cases = []
        for source in ds_cfg.sources:
            path = source.get("path")
            if path:
                ds = DatasetLoader.load(path)
                all_cases.extend(ds.eval_cases)
        dataset = _DS(eval_set_id="ab_run", eval_cases=all_cases)
        return await self.run(dataset)

    # ------------------------------------------------------------------
    # Comparison logic
    # ------------------------------------------------------------------

    def _compare(
        self,
        report_a: HarnessReport,
        report_b: HarnessReport,
    ) -> ABComparisonReport:
        results_a = {r.eval_case_id: r for r in report_a.eval_run.results}
        results_b = {r.eval_case_id: r for r in report_b.eval_run.results}

        cases: list[ABCaseResult] = []
        for case_id in sorted(results_a.keys() | results_b.keys()):
            r_a = results_a.get(case_id)
            r_b = results_b.get(case_id)

            score_a = r_a.overall_score if r_a else 0.0
            score_b = r_b.overall_score if r_b else 0.0
            passed_a = r_a.passed if r_a else False
            passed_b = r_b.passed if r_b else False

            metrics_a = self._extract_metrics(r_a)
            metrics_b = self._extract_metrics(r_b)
            name = (r_a or r_b).eval_case_name  # type: ignore[union-attr]

            cases.append(
                ABCaseResult(
                    eval_case_id=case_id,
                    eval_case_name=name,
                    score_a=score_a,
                    score_b=score_b,
                    passed_a=passed_a,
                    passed_b=passed_b,
                    metric_scores_a=metrics_a,
                    metric_scores_b=metrics_b,
                )
            )

        return ABComparisonReport(
            label_a=self.label_a,
            label_b=self.label_b,
            run_id_a=report_a.eval_run.run_id,
            run_id_b=report_b.eval_run.run_id,
            cases=cases,
        )

    @staticmethod
    def _extract_metrics(result: Any) -> dict[str, float]:
        if result is None:
            return {}
        metrics: dict[str, list[float]] = {}
        for tr in result.turn_results:
            for ms in tr.metric_scores:
                metrics.setdefault(ms.name, []).append(ms.value)
        return {k: sum(v) / len(v) for k, v in metrics.items()}
