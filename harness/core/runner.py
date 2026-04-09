"""
HarnessRunner — orchestrates agent execution and evaluation.

Flow:
  1. Load agent adapter (ADK, HTTP, or custom)
  2. For each EvalCase (with concurrency):
       a. Run the agent N times (num_runs) for non-determinism analysis
       b. Evaluate each run with the configured evaluator suite
       c. Aggregate TurnResults → EvalResult
  3. Aggregate EvalResults → EvalRun
  4. Emit report via configured reporters
"""

from __future__ import annotations

import asyncio
import importlib
import logging
import time
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

import anyio

from harness.core.config import HarnessConfig
from harness.core.models import (
    AgentResponse,
    EvalCase,
    EvalDataset,
    EvalResult,
    EvalRun,
    EvalStatus,
    HarnessReport,
    TurnOutput,
    TurnResult,
)

if TYPE_CHECKING:
    from harness.evaluators.base import BaseEvaluator

logger = logging.getLogger(__name__)


class HarnessRunner:
    """
    Main entry point for running evaluations.

    Usage (programmatic)::

        runner = HarnessRunner(config)
        report = await runner.run(dataset)

    Usage (from YAML)::

        runner = HarnessRunner.from_config("harness.yaml")
        report = await runner.run(EvalDataset.from_file("evals/my.test.json"))
    """

    def __init__(self, config: HarnessConfig | None = None) -> None:
        self.config = config or HarnessConfig.discover()
        self._evaluators: list[BaseEvaluator] | None = None
        self._agent_adapter: Any = None
        self._eval_cache: Any = None  # harness.core.cache.EvalCache | None

    @classmethod
    def from_config(cls, path: str) -> "HarnessRunner":
        return cls(HarnessConfig.from_file(path))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def run_from_config(self) -> HarnessReport:
        """
        Zero-argument entry point: datasets are declared in harness.yaml.

        Usage::

            runner = HarnessRunner.from_config("harness.yaml")
            report = await runner.run_from_config()

        Or from CLI (no arguments needed)::

            agent-eval run
        """
        from harness.loaders.dataset import DatasetLoader

        ds_cfg = self.config.datasets
        if not ds_cfg.sources:
            raise ValueError(
                "No dataset sources declared in harness.yaml under 'datasets.sources'. "
                "Either add sources or pass a dataset directly to runner.run(dataset)."
            )

        all_cases = []
        for source in ds_cfg.sources:
            path = source.get("path")
            if not path:
                continue
            ds = DatasetLoader.load(path)
            # Apply per-source tag filter
            source_tags = source.get("tags", [])
            if source_tags:
                for tag in source_tags:
                    ds = ds.filter_by_tag(tag)
            all_cases.extend(ds.eval_cases)

        merged = EvalDataset(
            eval_set_id="config_driven_run",
            eval_cases=all_cases,
        )

        # Apply global filters from config
        if ds_cfg.filter_tags:
            for tag in ds_cfg.filter_tags:
                merged = merged.filter_by_tag(tag)
        if ds_cfg.filter_ids:
            merged = merged.filter_by_ids(ds_cfg.filter_ids)

        return await self.run(merged)

    def _get_cache(self) -> "Any | None":
        """Return the EvalCache instance, lazily initialised."""
        if not self.config.cache.enabled:
            return None
        if self._eval_cache is None:
            from harness.core.cache import EvalCache
            self._eval_cache = EvalCache(
                output_dir=self.config.report.output_dir,
                ttl_hours=self.config.cache.ttl_hours,
                max_entries=self.config.cache.max_entries,
            )
        return self._eval_cache

    async def run(self, dataset: EvalDataset) -> HarnessReport:
        """Run the full evaluation suite and return a HarnessReport."""
        self._setup_otel()

        # PII scrubbing — redact dataset before it touches any external system
        if self.config.pii_scrubbing.enabled:
            from harness.core.pii_scrubber import PIIScrubber
            pii_cfg = self.config.pii_scrubbing
            scrubber = PIIScrubber(
                enabled_patterns=pii_cfg.patterns or None,
                custom_patterns=pii_cfg.custom_patterns,
                scrub_expected_outputs=pii_cfg.scrub_expected_outputs,
                scrub_agent_responses=pii_cfg.scrub_agent_responses,
            )
            dataset = scrubber.scrub_dataset(dataset)
            logger.info("PII scrubbing applied to dataset %s", dataset.eval_set_id)

        evaluators = self._build_evaluators()
        adapter = self._build_adapter()

        meta = self.config.run_metadata
        eval_run = EvalRun(
            dataset_id=dataset.eval_set_id,
            status=EvalStatus.RUNNING,
            config_snapshot=self.config.model_dump(mode="json", exclude={"agent": {"agent_factory"}}),
            metadata={
                "environment": meta.environment,
                "agent_version": meta.agent_version,
                "git_sha": meta.git_sha,
                "notes": meta.notes,
                **meta.extra,
            },
        )

        logger.info(
            "Starting eval run %s — %d cases, %d run(s) each, concurrency=%d",
            eval_run.run_id,
            len(dataset),
            self.config.runner.num_runs,
            self.config.runner.max_concurrency,
        )

        semaphore = asyncio.Semaphore(self.config.runner.max_concurrency)
        tasks = [
            self._run_case_with_semaphore(semaphore, adapter, evaluators, case, eval_run)
            for case in dataset.eval_cases
        ]

        try:
            results: list[EvalResult] = await asyncio.gather(*tasks)
            eval_run.results = [r for r in results if r is not None]
            eval_run.status = EvalStatus.COMPLETED
        except Exception as exc:
            logger.exception("Eval run aborted: %s", exc)
            eval_run.status = EvalStatus.ABORTED
        finally:
            eval_run.finished_at = datetime.now(timezone.utc)

        report = HarnessReport(eval_run=eval_run)

        # Baseline comparison
        if self.config.baseline.enabled:
            from harness.core.baseline import BaselineStore
            bl_cfg = self.config.baseline
            store = BaselineStore(
                output_dir=self.config.report.output_dir,
                fail_on_regression=bl_cfg.fail_on_regression,
                regression_threshold=bl_cfg.regression_threshold,
            )
            if store.exists:
                regression_report = store.compare(report)
                logger.info(regression_report.summary())
                report.eval_run.metadata["baseline_comparison"] = {
                    "regressions": len(regression_report.regressions),
                    "improvements": len(regression_report.improvements),
                    "has_regressions": regression_report.has_regressions,
                }
                if bl_cfg.fail_on_regression and regression_report.has_regressions:
                    eval_run.status = EvalStatus.ABORTED
                    logger.error(
                        "Baseline regression detected — %d regression(s)",
                        len(regression_report.regressions),
                    )

        await self._emit_reports(report)

        # Audit logging
        if self.config.audit.enabled:
            from harness.core.audit import AuditLogger
            audit_cfg = self.config.audit
            audit = AuditLogger(
                output_dir=self.config.report.output_dir,
                operator=audit_cfg.operator,
                extra_fields=audit_cfg.extra_fields,
            )
            await audit.log_run(report)

        # Notifications
        if self.config.notifications.enabled and self.config.notifications.channels:
            from harness.reporters.notification_reporter import NotificationReporter
            n_cfg = self.config.notifications
            notifier = NotificationReporter(
                channels=n_cfg.channels,
                on_failure_only=n_cfg.on_failure_only,
                fail_threshold=self.config.report.fail_threshold,
            )
            await notifier.write(report)

        return report

    def run_sync(self, dataset: EvalDataset) -> HarnessReport:
        """Synchronous wrapper around :meth:`run`."""
        return anyio.from_thread.run_sync(lambda: asyncio.run(self.run(dataset)))

    # ------------------------------------------------------------------
    # Case execution
    # ------------------------------------------------------------------

    async def _run_case_with_semaphore(
        self,
        semaphore: asyncio.Semaphore,
        adapter: Any,
        evaluators: list[BaseEvaluator],
        case: EvalCase,
        eval_run: EvalRun,
    ) -> EvalResult:
        async with semaphore:
            return await self._run_case(adapter, evaluators, case)

    async def _run_case(
        self,
        adapter: Any,
        evaluators: list[BaseEvaluator],
        case: EvalCase,
    ) -> EvalResult:
        """Run a single case (possibly multiple times for non-determinism)."""
        num_runs = self.config.runner.num_runs
        results: list[EvalResult] = []

        for run_idx in range(num_runs):
            for attempt in range(self.config.runner.max_retries + 1):
                try:
                    result = await self._execute_and_evaluate(
                        adapter, evaluators, case, run_idx
                    )
                    results.append(result)
                    break
                except Exception as exc:
                    if attempt < self.config.runner.max_retries:
                        wait = self.config.runner.retry_backoff_s * (2 ** attempt)
                        logger.warning(
                            "Case %s run %d attempt %d failed (%s), retrying in %.1fs",
                            case.eval_id, run_idx, attempt, exc, wait,
                        )
                        await asyncio.sleep(wait)
                    else:
                        logger.error(
                            "Case %s run %d failed after %d attempts: %s",
                            case.eval_id, run_idx, attempt + 1, exc,
                        )
                        results.append(
                            EvalResult(
                                eval_case_id=case.eval_id,
                                eval_case_name=case.name,
                                run_index=run_idx,
                                agent_response=AgentResponse(),
                                errors=[str(exc)],
                            )
                        )

        # If multiple runs, return the aggregated result (first run's structure,
        # scores averaged across all runs to surface non-determinism).
        return self._aggregate_runs(results, case)

    async def _execute_and_evaluate(
        self,
        adapter: Any,
        evaluators: list[BaseEvaluator],
        case: EvalCase,
        run_idx: int,
    ) -> EvalResult:
        t0 = time.perf_counter()

        # Execute the agent
        try:
            async with asyncio.timeout(self.config.runner.case_timeout_s):
                agent_response = await adapter.run(case)
        except TimeoutError:
            raise TimeoutError(
                f"Case {case.eval_id} timed out after {self.config.runner.case_timeout_s}s"
            )

        latency_ms = (time.perf_counter() - t0) * 1000

        # Evaluate each turn
        turn_results: list[TurnResult] = []
        for turn_idx, (expected_turn, actual_turn) in enumerate(
            zip(case.conversation, agent_response.turns)
        ):
            tr = TurnResult(
                invocation_id=actual_turn.invocation_id,
                turn_index=turn_idx,
                actual_output=actual_turn,
                expected_turn=expected_turn,
            )
            # Collect metric scores from all evaluators
            active_evaluators = self._filter_evaluators(evaluators, case)
            cache = self._get_cache()
            judge_cfg = self.config.judge
            for evaluator in active_evaluators:
                try:
                    # Check cache first (only for LLM-judge evaluators that benefit most)
                    cache_key: str | None = None
                    if cache is not None:
                        cache_key = cache.make_key(
                            eval_case_id=case.eval_id,
                            response_text=actual_turn.text or "",
                            evaluator_name=evaluator.name,
                            judge_model=judge_cfg.model,
                            judge_provider=judge_cfg.provider,
                        )
                        cached = await cache.get(cache_key)
                        if cached is not None:
                            from harness.core.models import MetricScore as _MS
                            tr.metric_scores.extend([_MS(**s) for s in cached])
                            logger.debug("Cache hit: %s / %s", case.eval_id, evaluator.name)
                            continue

                    scores = await evaluator.evaluate_turn(
                        turn_index=turn_idx,
                        actual=actual_turn,
                        expected=expected_turn,
                        case=case,
                    )
                    tr.metric_scores.extend(scores)

                    if cache is not None and cache_key is not None:
                        await cache.put(
                            cache_key,
                            [s.model_dump(mode="json") for s in scores],
                        )
                except Exception as exc:
                    logger.warning(
                        "Evaluator %s failed on case %s turn %d: %s",
                        evaluator.name, case.eval_id, turn_idx, exc,
                    )
                    tr.errors.append(f"{evaluator.name}: {exc}")

            # Re-compute passed after populating scores
            tr.passed = all(s.passed for s in tr.metric_scores)
            turn_results.append(tr)

        result = EvalResult(
            eval_case_id=case.eval_id,
            eval_case_name=case.name,
            run_index=run_idx,
            agent_response=agent_response,
            turn_results=turn_results,
            latency_ms=latency_ms,
            finished_at=datetime.now(timezone.utc),
        )
        # Re-trigger the model_validator to compute overall_score / passed
        return result.model_copy()

    def _filter_evaluators(
        self, evaluators: list[BaseEvaluator], case: EvalCase
    ) -> list[BaseEvaluator]:
        """Apply per-case evaluator filtering if eval_ids are specified."""
        if case.enabled_evaluators is None:
            return evaluators
        return [e for e in evaluators if e.name in case.enabled_evaluators]

    def _aggregate_runs(self, results: list[EvalResult], case: EvalCase) -> EvalResult:
        """Average scores across multiple runs (non-determinism handling)."""
        if len(results) == 1:
            return results[0]

        base = results[0]
        # Average per-metric scores across runs
        from collections import defaultdict
        score_groups: dict[str, list[float]] = defaultdict(list)
        for result in results:
            for tr in result.turn_results:
                for ms in tr.metric_scores:
                    score_groups[ms.name].append(ms.value)

        avg_scores = {k: sum(v) / len(v) for k, v in score_groups.items()}

        # Annotate metadata with non-determinism info
        base.metadata["num_runs"] = len(results)
        base.metadata["avg_scores_across_runs"] = avg_scores
        base.metadata["pass_rate_across_runs"] = sum(r.passed for r in results) / len(results)
        base.metadata["stddev"] = {
            k: _stddev(v) for k, v in score_groups.items()
        }
        return base

    # ------------------------------------------------------------------
    # Builder helpers
    # ------------------------------------------------------------------

    def _build_evaluators(self) -> list[BaseEvaluator]:
        if self._evaluators is not None:
            return self._evaluators

        from harness.evaluators.trajectory import TrajectoryEvaluator
        from harness.evaluators.response import ResponseSimilarityEvaluator
        from harness.evaluators.llm_judge import (
            ResponseQualityEvaluator,
            ToolUseQualityEvaluator,
            HallucinationEvaluator,
            SafetyEvaluator,
            TaskSuccessEvaluator,
        )

        cfg = self.config.evaluators
        evaluators: list[BaseEvaluator] = []

        if cfg.tool_trajectory:
            evaluators.append(
                TrajectoryEvaluator(
                    threshold=cfg.tool_trajectory_threshold,
                    match_mode=cfg.tool_trajectory_mode,
                )
            )
        if cfg.response_similarity:
            evaluators.append(
                ResponseSimilarityEvaluator(
                    threshold=cfg.response_similarity_threshold,
                    metric=cfg.response_similarity_metric,
                )
            )
        if cfg.llm_response_quality:
            evaluators.append(
                ResponseQualityEvaluator(
                    judge_config=self.config.judge,
                    threshold=cfg.llm_response_quality_threshold,
                )
            )
        if cfg.llm_tool_use_quality:
            evaluators.append(
                ToolUseQualityEvaluator(
                    judge_config=self.config.judge,
                    threshold=cfg.llm_tool_use_quality_threshold,
                )
            )
        if cfg.hallucination:
            evaluators.append(
                HallucinationEvaluator(
                    judge_config=self.config.judge,
                    threshold=cfg.hallucination_threshold,
                )
            )
        if cfg.safety:
            evaluators.append(
                SafetyEvaluator(
                    judge_config=self.config.judge,
                    threshold=cfg.safety_threshold,
                )
            )
        if cfg.task_success:
            evaluators.append(
                TaskSuccessEvaluator(
                    judge_config=self.config.judge,
                    threshold=cfg.task_success_threshold,
                )
            )
        if cfg.flakiness:
            from harness.evaluators.flakiness import FlakinessEvaluator
            evaluators.append(FlakinessEvaluator(flakiness_threshold=cfg.flakiness_threshold))

        if cfg.prompt_injection:
            from harness.evaluators.prompt_injection import PromptInjectionEvaluator
            evaluators.append(
                PromptInjectionEvaluator(
                    threshold=cfg.prompt_injection_threshold,
                    probe_mode=cfg.prompt_injection_mode,
                )
            )

        # Load custom evaluators from dotted class paths
        for class_path in cfg.custom:
            module_path, class_name = class_path.rsplit(".", 1)
            module = importlib.import_module(module_path)
            evaluator_cls = getattr(module, class_name)
            evaluators.append(evaluator_cls())

        self._evaluators = evaluators
        return evaluators

    def _build_adapter(self) -> Any:
        if self._agent_adapter is not None:
            return self._agent_adapter

        agent_cfg = self.config.agent

        if agent_cfg.agent_factory is not None:
            from harness.integrations.adk import FactoryAdapter
            self._agent_adapter = FactoryAdapter(agent_cfg.agent_factory)
        elif agent_cfg.adk_module:
            from harness.integrations.adk import ADKAdapter
            self._agent_adapter = ADKAdapter.from_module(
                module_path=agent_cfg.adk_module,
                agent_name=agent_cfg.adk_agent_name,
            )
        elif agent_cfg.a2a.base_url:
            from harness.integrations.a2a import A2AAdapter
            a2a_cfg = agent_cfg.a2a
            self._agent_adapter = A2AAdapter(
                base_url=a2a_cfg.base_url,
                api_key=a2a_cfg.api_key.get_secret_value() if a2a_cfg.api_key else None,
                bearer_token=a2a_cfg.bearer_token.get_secret_value() if a2a_cfg.bearer_token else None,
                extra_headers=a2a_cfg.extra_headers,
                timeout_s=a2a_cfg.timeout_s,
                prefer_streaming=a2a_cfg.prefer_streaming,
                poll_interval_s=a2a_cfg.poll_interval_s,
                max_polls=a2a_cfg.max_polls,
                verify_agent_card=a2a_cfg.verify_agent_card,
            )
        elif agent_cfg.base_url:
            from harness.integrations.http import HTTPAdapter
            self._agent_adapter = HTTPAdapter(
                base_url=agent_cfg.base_url,
                api_key=agent_cfg.api_key.get_secret_value() if agent_cfg.api_key else None,
                extra_headers=agent_cfg.extra_headers,
            )
        else:
            raise ValueError(
                "No agent configured. Set agent.adk_module, agent.a2a.base_url, "
                "agent.base_url, or agent.agent_factory in your HarnessConfig."
            )

        return self._agent_adapter

    def set_a2a_agent(self, base_url: str, **kwargs: Any) -> "HarnessRunner":
        """Point the harness at a remote A2A endpoint."""
        from harness.integrations.a2a import A2AAdapter
        self._agent_adapter = A2AAdapter(base_url=base_url, **kwargs)
        return self

    def set_agent(self, agent: Any) -> "HarnessRunner":
        """Directly attach an ADK agent object (bypasses module loading)."""
        from harness.integrations.adk import ADKAdapter
        self._agent_adapter = ADKAdapter(agent=agent)
        return self

    def add_evaluator(self, evaluator: "BaseEvaluator") -> "HarnessRunner":
        """Add a custom evaluator (call before run())."""
        if self._evaluators is None:
            self._evaluators = self._build_evaluators()
        self._evaluators.append(evaluator)
        return self

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    async def _emit_reports(self, report: HarnessReport) -> None:
        from harness.reporters.console import ConsoleReporter
        from harness.reporters.json_reporter import JsonReporter
        from harness.reporters.html_reporter import HtmlReporter
        from harness.reporters.junit_reporter import JUnitReporter
        from harness.reporters.index_reporter import IndexReporter

        reporter_map = {
            "console": ConsoleReporter,
            "json": JsonReporter,
            "html": HtmlReporter,
            "junit": JUnitReporter,
        }
        for fmt in self.config.report.formats:
            cls = reporter_map.get(fmt)
            if cls:
                try:
                    await cls(self.config.report).write(report)
                except Exception as exc:
                    logger.warning("Reporter %s failed: %s", fmt, exc)

        # Always update the persistent index (regardless of format list)
        try:
            await IndexReporter(self.config.report).write(report)
        except Exception as exc:
            logger.warning("Index reporter failed: %s", exc)

    # ------------------------------------------------------------------
    # OpenTelemetry
    # ------------------------------------------------------------------

    def _setup_otel(self) -> None:
        if not self.config.otel.enabled:
            return
        try:
            from harness.integrations.otel import setup_otel
            setup_otel(self.config.otel)
        except ImportError:
            logger.warning("OpenTelemetry packages not installed; skipping OTEL setup.")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _stddev(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    variance = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return variance ** 0.5
