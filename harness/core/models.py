"""
Core data models for the agent test harness.

These models are deliberately framework-agnostic but map cleanly
to Google ADK's EvalCase / conversation format so ADK eval sets
can be loaded with zero transformation.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


# ---------------------------------------------------------------------------
# Primitive building blocks
# ---------------------------------------------------------------------------


class ContentPart(BaseModel):
    """Single piece of message content (text, image, etc.)."""

    type: Literal["text", "image_url", "tool_result"] = "text"
    text: str | None = None
    image_url: str | None = None
    tool_call_id: str | None = None
    content: Any = None  # raw tool result payload

    @classmethod
    def from_text(cls, text: str) -> "ContentPart":
        return cls(type="text", text=text)


class Message(BaseModel):
    """A single message in a conversation (user, model, tool, system)."""

    role: Literal["user", "model", "assistant", "tool", "system"]
    parts: list[ContentPart] = Field(default_factory=list)

    @classmethod
    def user(cls, text: str) -> "Message":
        return cls(role="user", parts=[ContentPart.from_text(text)])

    @classmethod
    def assistant(cls, text: str) -> "Message":
        return cls(role="model", parts=[ContentPart.from_text(text)])

    @property
    def text(self) -> str:
        """Concatenate all text parts into a single string."""
        return " ".join(p.text or "" for p in self.parts if p.text).strip()


class ToolCall(BaseModel):
    """A single tool / function call made by the agent."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str
    args: dict[str, Any] = Field(default_factory=dict)
    result: Any = None
    error: str | None = None
    latency_ms: float | None = None

    @property
    def succeeded(self) -> bool:
        return self.error is None


# ---------------------------------------------------------------------------
# Turn-level models (one user→agent exchange)
# ---------------------------------------------------------------------------


class TurnInput(BaseModel):
    """Input for a single conversational turn."""

    user_content: Message
    context: dict[str, Any] = Field(default_factory=dict)


class TurnOutput(BaseModel):
    """Everything the agent produced in a single turn."""

    invocation_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    final_response: Message | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    intermediate_responses: list[Message] = Field(default_factory=list)
    latency_ms: float | None = None
    token_usage: dict[str, int] = Field(default_factory=dict)
    raw_trace: dict[str, Any] | None = None
    error: str | None = None

    @property
    def tool_names(self) -> list[str]:
        return [tc.name for tc in self.tool_calls]


class AgentResponse(BaseModel):
    """Full multi-turn response from running an agent against an eval case."""

    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    turns: list[TurnOutput] = Field(default_factory=list)
    total_latency_ms: float | None = None
    total_tokens: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def final_turn(self) -> TurnOutput | None:
        return self.turns[-1] if self.turns else None

    @property
    def all_tool_calls(self) -> list[ToolCall]:
        return [tc for turn in self.turns for tc in turn.tool_calls]


# ---------------------------------------------------------------------------
# Reference / expected data
# ---------------------------------------------------------------------------


class ExpectedToolUse(BaseModel):
    """Expected tool call in a reference trajectory."""

    name: str
    args: dict[str, Any] | None = None  # None = any args are acceptable
    match_mode: Literal["exact", "subset", "name_only"] = "name_only"


class ExpectedTurn(BaseModel):
    """Reference data for a single turn in an eval case."""

    invocation_id: str | None = None
    user_content: Message
    final_response: Message | None = None
    tool_uses: list[ExpectedToolUse] = Field(default_factory=list)
    rubric: str | None = None  # free-text rubric for LLM judge
    metadata: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Eval case (the unit of evaluation)
# ---------------------------------------------------------------------------


class SessionInput(BaseModel):
    """Initial session context passed to the agent."""

    app_name: str = "agent"
    user_id: str = "test_user"
    state: dict[str, Any] = Field(default_factory=dict)


class EvalCase(BaseModel):
    """
    A single evaluation case: a scenario with expected inputs/outputs.

    Maps 1-to-1 with an ADK EvalCase in a .test.json file.
    """

    eval_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str | None = None
    description: str | None = None
    tags: list[str] = Field(default_factory=list)
    session_input: SessionInput = Field(default_factory=SessionInput)
    conversation: list[ExpectedTurn] = Field(default_factory=list)
    enabled_evaluators: list[str] | None = None  # None → use dataset/run defaults
    criteria_overrides: dict[str, float] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def num_turns(self) -> int:
        return len(self.conversation)

    @property
    def is_multi_turn(self) -> bool:
        return self.num_turns > 1


# ---------------------------------------------------------------------------
# Eval dataset
# ---------------------------------------------------------------------------


class EvalDataset(BaseModel):
    """
    A collection of EvalCases, plus dataset-level defaults.

    Compatible with ADK's .test.json format when loaded via
    ``EvalDataset.from_file()``.
    """

    eval_set_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str | None = None
    description: str | None = None
    version: str = "1.0"
    eval_cases: list[EvalCase] = Field(default_factory=list)
    default_criteria: dict[str, float] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_file(cls, path: str) -> "EvalDataset":
        """Load from a .test.json, .yaml, or .jsonl file."""
        from harness.loaders.dataset import DatasetLoader

        return DatasetLoader.load(path)

    def filter_by_tag(self, tag: str) -> "EvalDataset":
        cases = [c for c in self.eval_cases if tag in c.tags]
        return self.model_copy(update={"eval_cases": cases})

    def filter_by_ids(self, ids: list[str]) -> "EvalDataset":
        cases = [c for c in self.eval_cases if c.eval_id in ids]
        return self.model_copy(update={"eval_cases": cases})

    def __len__(self) -> int:
        return len(self.eval_cases)


# ---------------------------------------------------------------------------
# Evaluation result models
# ---------------------------------------------------------------------------


class MetricScore(BaseModel):
    """Score for a single metric."""

    name: str
    value: float  # typically 0.0–1.0
    threshold: float = 0.0
    passed: bool = True
    reasoning: str | None = None
    raw_output: Any = None

    @model_validator(mode="after")
    def set_passed(self) -> "MetricScore":
        if self.threshold > 0:
            self.passed = self.value >= self.threshold
        return self


class TurnResult(BaseModel):
    """Evaluation result for a single conversational turn."""

    invocation_id: str
    turn_index: int
    actual_output: TurnOutput
    expected_turn: ExpectedTurn | None = None
    metric_scores: list[MetricScore] = Field(default_factory=list)
    passed: bool = True
    errors: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def compute_passed(self) -> "TurnResult":
        if self.metric_scores:
            self.passed = all(s.passed for s in self.metric_scores)
        return self


class EvalResult(BaseModel):
    """Complete evaluation result for one EvalCase × one run."""

    result_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    eval_case_id: str
    eval_case_name: str | None = None
    run_index: int = 0  # for multi-run non-determinism analysis
    agent_response: AgentResponse
    turn_results: list[TurnResult] = Field(default_factory=list)
    overall_score: float = 0.0
    passed: bool = False
    latency_ms: float | None = None
    started_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    finished_at: datetime | None = None
    errors: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def compute_overall(self) -> "EvalResult":
        if self.turn_results:
            scores = [
                s.value
                for tr in self.turn_results
                for s in tr.metric_scores
            ]
            self.overall_score = sum(scores) / len(scores) if scores else 0.0
            self.passed = all(tr.passed for tr in self.turn_results)
        return self


class EvalStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    ABORTED = "aborted"


class EvalRun(BaseModel):
    """
    Aggregates all EvalResults across an entire HarnessRunner execution.
    One EvalRun = one invocation of ``runner.run(dataset)``.
    """

    run_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    dataset_id: str
    status: EvalStatus = EvalStatus.PENDING
    results: list[EvalResult] = Field(default_factory=list)
    started_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    finished_at: datetime | None = None
    config_snapshot: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

    # --- derived stats (computed lazily) ---

    @property
    def total_cases(self) -> int:
        return len(self.results)

    @property
    def passed_cases(self) -> int:
        return sum(1 for r in self.results if r.passed)

    @property
    def failed_cases(self) -> int:
        return self.total_cases - self.passed_cases

    @property
    def pass_rate(self) -> float:
        return self.passed_cases / self.total_cases if self.total_cases else 0.0

    @property
    def avg_score(self) -> float:
        scores = [r.overall_score for r in self.results]
        return sum(scores) / len(scores) if scores else 0.0

    @property
    def avg_latency_ms(self) -> float | None:
        lats = [r.latency_ms for r in self.results if r.latency_ms is not None]
        return sum(lats) / len(lats) if lats else None

    def per_metric_scores(self) -> dict[str, float]:
        """Average score per metric name across all results."""
        totals: dict[str, list[float]] = {}
        for result in self.results:
            for turn_result in result.turn_results:
                for ms in turn_result.metric_scores:
                    totals.setdefault(ms.name, []).append(ms.value)
        return {k: sum(v) / len(v) for k, v in totals.items()}


class HarnessReport(BaseModel):
    """
    Top-level report produced after running the harness.
    Can be serialised to JSON, rendered as HTML, or exported as JUnit XML.
    """

    report_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    eval_run: EvalRun
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    harness_version: str = "0.1.0"
    metadata: dict[str, Any] = Field(default_factory=dict)

    def summary(self) -> str:
        run = self.eval_run
        lines = [
            f"╔══════════════════════════════════════╗",
            f"║        AGENT EVALUATION REPORT       ║",
            f"╚══════════════════════════════════════╝",
            f"  Run ID      : {run.run_id}",
            f"  Status      : {run.status.value.upper()}",
            f"  Cases       : {run.total_cases}",
            f"  Passed      : {run.passed_cases}  ({run.pass_rate:.1%})",
            f"  Failed      : {run.failed_cases}",
            f"  Avg Score   : {run.avg_score:.3f}",
        ]
        if run.avg_latency_ms is not None:
            lines.append(f"  Avg Latency : {run.avg_latency_ms:.0f} ms")
        lines.append("")
        lines.append("  Per-Metric Averages:")
        for metric, score in run.per_metric_scores().items():
            lines.append(f"    {metric:<40} {score:.3f}")
        return "\n".join(lines)
