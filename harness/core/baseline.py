"""
Baseline tracking and regression detection.

Stores a "golden" snapshot of metric scores per eval case.  Each subsequent
run is compared against the baseline to surface regressions (score drops) and
improvements.

Storage: JSON file in the output directory — no external DB dependency.
The baseline can be promoted from any passing run.

Workflow
--------
1. Run evals normally.
2. Promote a good run as the new baseline::

       agent-eval baseline promote eval-results/eval-report-latest.json

3. Future runs automatically compare against the baseline and flag regressions
   in the console, JSON, and HTML reports.

4. In CI, set ``baseline.fail_on_regression: true`` to break the build on any
   metric score drop > ``regression_threshold``.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from harness.core.models import EvalResult, HarnessReport

logger = logging.getLogger(__name__)

_BASELINE_FILE = "baseline.json"


@dataclass
class BaselineCaseEntry:
    eval_case_id: str
    eval_case_name: str | None
    metric_scores: dict[str, float]          # metric_name → avg score
    overall_score: float
    passed: bool
    promoted_at: str = ""
    run_id: str = ""


@dataclass
class BaselineStore:
    """
    Reads/writes a baseline JSON file and exposes regression comparison.
    """

    output_dir: Path
    fail_on_regression: bool = False
    regression_threshold: float = 0.05      # score drop > 5% = regression

    # loaded lazily
    _entries: dict[str, BaselineCaseEntry] = field(default_factory=dict, repr=False)
    _loaded: bool = field(default=False, repr=False)

    @property
    def path(self) -> Path:
        return self.output_dir / _BASELINE_FILE

    @property
    def exists(self) -> bool:
        return self.path.exists()

    # ------------------------------------------------------------------
    # Load / promote
    # ------------------------------------------------------------------

    def load(self) -> None:
        if self._loaded:
            return
        if not self.path.exists():
            self._loaded = True
            return
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        for case_id, entry_raw in raw.get("cases", {}).items():
            self._entries[case_id] = BaselineCaseEntry(**entry_raw)
        self._loaded = True
        logger.info("Loaded baseline from %s (%d cases)", self.path, len(self._entries))

    def promote(self, report: "HarnessReport") -> None:
        """Pin the scores in *report* as the new baseline."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        now = datetime.now(timezone.utc).isoformat()
        run_id = report.eval_run.run_id

        cases: dict[str, dict] = {}
        for result in report.eval_run.results:
            metric_scores: dict[str, float] = {}
            for tr in result.turn_results:
                for ms in tr.metric_scores:
                    existing = metric_scores.get(ms.name, [])
                    if isinstance(existing, list):
                        existing.append(ms.value)
                    else:
                        existing = [existing, ms.value]
                    metric_scores[ms.name] = existing  # type: ignore[assignment]

            # Average across turns
            avg_scores = {
                k: sum(v) / len(v) if isinstance(v, list) else v
                for k, v in metric_scores.items()
            }

            cases[result.eval_case_id] = {
                "eval_case_id": result.eval_case_id,
                "eval_case_name": result.eval_case_name,
                "metric_scores": avg_scores,
                "overall_score": result.overall_score,
                "passed": result.passed,
                "promoted_at": now,
                "run_id": run_id,
            }

        payload = {
            "promoted_at": now,
            "promoted_from_run": run_id,
            "cases": cases,
        }
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        logger.info("Baseline promoted from run %s → %s", run_id, self.path)

        # Invalidate cache
        self._loaded = False
        self._entries.clear()

    # ------------------------------------------------------------------
    # Comparison
    # ------------------------------------------------------------------

    def compare(self, report: "HarnessReport") -> "RegressionReport":
        """Compare *report* against the stored baseline."""
        self.load()
        regressions: list[RegressionItem] = []
        improvements: list[RegressionItem] = []
        new_cases: list[str] = []
        missing_cases: list[str] = []

        current_ids = {r.eval_case_id for r in report.eval_run.results}
        baseline_ids = set(self._entries.keys())

        new_cases = sorted(current_ids - baseline_ids)
        missing_cases = sorted(baseline_ids - current_ids)

        for result in report.eval_run.results:
            case_id = result.eval_case_id
            if case_id not in self._entries:
                continue

            baseline = self._entries[case_id]

            # Compare per-metric
            current_metrics: dict[str, float] = {}
            for tr in result.turn_results:
                for ms in tr.metric_scores:
                    vals = current_metrics.setdefault(ms.name, [])
                    if isinstance(vals, list):
                        vals.append(ms.value)

            current_avg = {
                k: sum(v) / len(v) if isinstance(v, list) else v
                for k, v in current_metrics.items()
            }

            for metric, current_score in current_avg.items():
                baseline_score = baseline.metric_scores.get(metric)
                if baseline_score is None:
                    continue
                delta = current_score - baseline_score
                if delta < -self.regression_threshold:
                    regressions.append(RegressionItem(
                        eval_case_id=case_id,
                        eval_case_name=result.eval_case_name,
                        metric=metric,
                        baseline_score=baseline_score,
                        current_score=current_score,
                        delta=delta,
                    ))
                elif delta > self.regression_threshold:
                    improvements.append(RegressionItem(
                        eval_case_id=case_id,
                        eval_case_name=result.eval_case_name,
                        metric=metric,
                        baseline_score=baseline_score,
                        current_score=current_score,
                        delta=delta,
                    ))

        return RegressionReport(
            has_baseline=self.exists,
            regressions=regressions,
            improvements=improvements,
            new_cases=new_cases,
            missing_cases=missing_cases,
        )


@dataclass
class RegressionItem:
    eval_case_id: str
    eval_case_name: str | None
    metric: str
    baseline_score: float
    current_score: float
    delta: float               # negative = regression, positive = improvement

    @property
    def pct_change(self) -> float:
        if self.baseline_score == 0:
            return 0.0
        return self.delta / self.baseline_score * 100


@dataclass
class RegressionReport:
    has_baseline: bool
    regressions: list[RegressionItem]
    improvements: list[RegressionItem]
    new_cases: list[str]
    missing_cases: list[str]

    @property
    def has_regressions(self) -> bool:
        return bool(self.regressions)

    def summary(self) -> str:
        if not self.has_baseline:
            return "No baseline established. Run `agent-eval baseline promote <report>` to set one."
        lines = [
            f"Baseline comparison: {len(self.regressions)} regression(s), "
            f"{len(self.improvements)} improvement(s), "
            f"{len(self.new_cases)} new case(s), "
            f"{len(self.missing_cases)} missing case(s)",
        ]
        if self.regressions:
            lines.append("\nRegressions:")
            for r in self.regressions:
                lines.append(
                    f"  ✗ {r.eval_case_id} [{r.metric}]: "
                    f"{r.baseline_score:.3f} → {r.current_score:.3f} "
                    f"({r.pct_change:+.1f}%)"
                )
        if self.improvements:
            lines.append("\nImprovements:")
            for r in self.improvements:
                lines.append(
                    f"  ✓ {r.eval_case_id} [{r.metric}]: "
                    f"{r.baseline_score:.3f} → {r.current_score:.3f} "
                    f"({r.pct_change:+.1f}%)"
                )
        return "\n".join(lines)
