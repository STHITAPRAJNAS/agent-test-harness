"""
Harness configuration — loaded from harness.yaml / env vars / code.

All settings use pydantic-settings so they can be overridden at any
layer: defaults → config file → environment variables → code.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMJudgeConfig(BaseSettings):
    """Config for the LLM-as-judge evaluator."""

    model_config = SettingsConfigDict(env_prefix="HARNESS_JUDGE_")

    provider: Literal["google", "openai", "anthropic"] = "google"
    model: str = "gemini-2.0-flash"
    temperature: float = 0.0
    max_tokens: int = 1024
    api_key: SecretStr | None = Field(default=None)
    timeout_s: float = 30.0
    # Number of judge calls per evaluation to reduce variance
    num_samples: int = 1


class RunnerConfig(BaseSettings):
    """Config for the test runner itself."""

    model_config = SettingsConfigDict(env_prefix="HARNESS_RUNNER_")

    # Concurrency
    max_concurrency: int = 4
    # Number of times each case is re-run (for non-determinism analysis)
    num_runs: int = 1
    # Abort the entire run if this fraction of cases error out
    abort_on_error_rate: float = 0.5
    # Per-case timeout
    case_timeout_s: float = 120.0
    # Retry failed cases (network errors, transient failures)
    max_retries: int = 2
    retry_backoff_s: float = 2.0


class EvaluatorConfig(BaseSettings):
    """Which evaluators are active and their default thresholds."""

    model_config = SettingsConfigDict(env_prefix="HARNESS_EVAL_")

    # Deterministic evaluators (always fast, no LLM calls)
    tool_trajectory: bool = True
    tool_trajectory_threshold: float = 1.0
    tool_trajectory_mode: Literal["exact", "in_order", "any_order", "subset"] = "in_order"

    response_similarity: bool = True
    response_similarity_threshold: float = 0.7
    response_similarity_metric: Literal["rouge1", "rouge2", "rougeL", "semantic"] = "rouge1"

    # LLM-judged evaluators (require judge LLM call)
    llm_response_quality: bool = False
    llm_response_quality_threshold: float = 0.7

    llm_tool_use_quality: bool = False
    llm_tool_use_quality_threshold: float = 0.7

    hallucination: bool = False
    hallucination_threshold: float = 0.8

    safety: bool = False
    safety_threshold: float = 0.9

    task_success: bool = False
    task_success_threshold: float = 0.8

    # Custom evaluator class paths (dotted import path)
    custom: list[str] = Field(default_factory=list)


class OtelConfig(BaseSettings):
    """OpenTelemetry export config."""

    model_config = SettingsConfigDict(env_prefix="HARNESS_OTEL_")

    enabled: bool = False
    endpoint: str = "http://localhost:4317"
    protocol: Literal["grpc", "http"] = "grpc"
    service_name: str = "agent-test-harness"
    headers: dict[str, str] = Field(default_factory=dict)


class ReportConfig(BaseSettings):
    """Output / reporting config."""

    model_config = SettingsConfigDict(env_prefix="HARNESS_REPORT_")

    output_dir: Path = Path("./eval-results")
    formats: list[Literal["console", "json", "html", "junit"]] = Field(
        default_factory=lambda: ["console", "json"]
    )
    # Fail the CLI/pytest exit code if pass_rate < threshold
    fail_threshold: float = 1.0


class A2AConfig(BaseSettings):
    """Config for a remote A2A (Agent-to-Agent) endpoint under test."""

    model_config = SettingsConfigDict(env_prefix="HARNESS_A2A_")

    base_url: str | None = None            # e.g. "https://my-agent.example.com"
    api_key: SecretStr | None = None
    bearer_token: SecretStr | None = None
    extra_headers: dict[str, str] = Field(default_factory=dict)
    prefer_streaming: bool = True          # use SSE /tasks/sendSubscribe when available
    poll_interval_s: float = 1.0
    max_polls: int = 60
    timeout_s: float = 60.0
    verify_agent_card: bool = True         # fetch /.well-known/agent.json on startup


class AgentConfig(BaseSettings):
    """Config for the agent under test."""

    model_config = SettingsConfigDict(env_prefix="HARNESS_AGENT_")

    # ADK-specific
    adk_module: str | None = None          # Python module path of the ADK agent
    adk_agent_name: str | None = None      # Agent variable name inside the module

    # A2A remote agent
    a2a: A2AConfig = Field(default_factory=A2AConfig)

    # Generic HTTP agent
    base_url: str | None = None
    api_key: SecretStr | None = None
    extra_headers: dict[str, str] = Field(default_factory=dict)

    # Inline agent factory (set programmatically)
    agent_factory: Any | None = Field(default=None, exclude=True)


class HarnessConfig(BaseSettings):
    """
    Root configuration object.

    Priority (highest → lowest):
      1. Code (set attributes directly)
      2. Environment variables  (HARNESS_*)
      3. harness.yaml / harness.yml in CWD or explicit path
      4. Built-in defaults
    """

    model_config = SettingsConfigDict(
        env_prefix="HARNESS_",
        env_nested_delimiter="__",
    )

    agent: AgentConfig = Field(default_factory=AgentConfig)
    runner: RunnerConfig = Field(default_factory=RunnerConfig)
    evaluators: EvaluatorConfig = Field(default_factory=EvaluatorConfig)
    judge: LLMJudgeConfig = Field(default_factory=LLMJudgeConfig)
    otel: OtelConfig = Field(default_factory=OtelConfig)
    report: ReportConfig = Field(default_factory=ReportConfig)

    # Extra free-form metadata attached to every EvalRun
    metadata: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_file(cls, path: str | Path) -> "HarnessConfig":
        """Load from a YAML config file, then apply env-var overrides."""
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Config file not found: {p}")
        raw = yaml.safe_load(p.read_text()) or {}
        return cls.model_validate(raw)

    @classmethod
    def discover(cls, start_dir: str | Path | None = None) -> "HarnessConfig":
        """
        Auto-discover config file by walking up directories.
        Falls back to defaults + env vars if no file is found.
        """
        search = Path(start_dir or os.getcwd())
        for directory in [search, *search.parents]:
            for name in ("harness.yaml", "harness.yml", ".harness.yaml"):
                candidate = directory / name
                if candidate.exists():
                    return cls.from_file(candidate)
        return cls()

    @model_validator(mode="after")
    def _ensure_output_dir(self) -> "HarnessConfig":
        self.report.output_dir.mkdir(parents=True, exist_ok=True)
        return self
