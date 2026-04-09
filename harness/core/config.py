"""
Harness configuration — loaded from harness.yaml / env vars / code.

Priority chain (highest → lowest):
  1. Code — set attributes on the returned HarnessConfig object
  2. Environment variables — HARNESS_<SECTION>__<KEY>
  3. harness.yaml / harness.yml / .harness.yaml found by walking up from CWD
  4. Built-in defaults

Zero-code usage::

    # harness.yaml declares everything; just run:
    agent-eval run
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
    num_samples: int = 1  # repeat judge calls and average to reduce variance


class RunnerConfig(BaseSettings):
    """Config for the test runner itself."""

    model_config = SettingsConfigDict(env_prefix="HARNESS_RUNNER_")

    max_concurrency: int = 4
    num_runs: int = 1           # repeat each case N times for non-determinism analysis
    abort_on_error_rate: float = 0.5
    case_timeout_s: float = 120.0
    max_retries: int = 2
    retry_backoff_s: float = 2.0


class EvaluatorConfig(BaseSettings):
    """Which evaluators are active and their default thresholds."""

    model_config = SettingsConfigDict(env_prefix="HARNESS_EVAL_")

    # --- Deterministic (always fast, no LLM calls) ---
    tool_trajectory: bool = True
    tool_trajectory_threshold: float = 1.0
    tool_trajectory_mode: Literal["exact", "in_order", "any_order", "subset"] = "in_order"

    response_similarity: bool = True
    response_similarity_threshold: float = 0.7
    response_similarity_metric: Literal["rouge1", "rouge2", "rougeL", "semantic"] = "rouge1"

    # --- LLM-judged (require a judge LLM call) ---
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

    # Custom evaluator dotted class paths: "mypackage.evals.MyEvaluator"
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
        default_factory=lambda: ["console", "json", "html"]
    )
    title: str = "Agent Evaluation Report"
    # CLI/pytest exit non-zero when pass_rate < fail_threshold
    fail_threshold: float = 1.0
    # Auto-open the HTML report in the default browser after a run
    open_browser: bool = False
    # Keep only the N most recent report sets (0 = keep all)
    keep_reports: int = 0


class A2AConfig(BaseSettings):
    """Config for a remote A2A endpoint under test."""

    model_config = SettingsConfigDict(env_prefix="HARNESS_A2A_")

    base_url: str | None = None
    api_key: SecretStr | None = None
    bearer_token: SecretStr | None = None
    extra_headers: dict[str, str] = Field(default_factory=dict)
    prefer_streaming: bool = True
    poll_interval_s: float = 1.0
    max_polls: int = 60
    timeout_s: float = 60.0
    verify_agent_card: bool = True


class AgentConfig(BaseSettings):
    """Config for the agent under test."""

    model_config = SettingsConfigDict(env_prefix="HARNESS_AGENT_")

    # ADK agent (Python module)
    adk_module: str | None = None
    adk_agent_name: str | None = None

    # Remote A2A endpoint
    a2a: A2AConfig = Field(default_factory=A2AConfig)

    # Generic HTTP agent
    base_url: str | None = None
    api_key: SecretStr | None = None
    extra_headers: dict[str, str] = Field(default_factory=dict)

    # Set programmatically only (not YAML / env)
    agent_factory: Any | None = Field(default=None, exclude=True)


class DatasetConfig(BaseSettings):
    """
    Declares eval datasets directly in harness.yaml so the CLI needs
    zero arguments to locate test cases.

    Example::

        datasets:
          - path: evals/smoke.test.json
            tags: [smoke]
          - path: evals/regression/
            tags: [regression]
    """

    model_config = SettingsConfigDict(env_prefix="HARNESS_DATASET_")

    # List of dataset entries: {path, tags, ids}
    sources: list[dict[str, Any]] = Field(default_factory=list)
    # Global tag filter applied on top of per-source tags
    filter_tags: list[str] = Field(default_factory=list)
    # Run only specific eval IDs
    filter_ids: list[str] = Field(default_factory=list)


class RunMetadata(BaseSettings):
    """
    Free-form metadata attached to every EvalRun.
    Useful for tracking environment, version, git commit, etc.
    """

    model_config = SettingsConfigDict(env_prefix="HARNESS_META_")

    environment: str = "local"        # e.g. local | ci | staging | production
    agent_version: str = ""
    git_sha: str = ""                 # auto-populated if empty and git is available
    notes: str = ""
    extra: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _auto_git_sha(self) -> "RunMetadata":
        if not self.git_sha:
            try:
                import subprocess
                sha = subprocess.check_output(
                    ["git", "rev-parse", "--short", "HEAD"],
                    stderr=subprocess.DEVNULL,
                    text=True,
                ).strip()
                self.git_sha = sha
            except Exception:
                pass
        return self


class HarnessConfig(BaseSettings):
    """
    Root configuration.  Load from YAML, env vars, or both.

    Zero-code workflow — put everything in harness.yaml::

        agent:
          adk_module: my_package.agent

        datasets:
          sources:
            - path: evals/

        report:
          formats: [console, json, html, junit]
          open_browser: true

    Then just run::

        agent-eval run
    """

    model_config = SettingsConfigDict(
        env_prefix="HARNESS_",
        env_nested_delimiter="__",
    )

    agent: AgentConfig = Field(default_factory=AgentConfig)
    datasets: DatasetConfig = Field(default_factory=DatasetConfig)
    runner: RunnerConfig = Field(default_factory=RunnerConfig)
    evaluators: EvaluatorConfig = Field(default_factory=EvaluatorConfig)
    judge: LLMJudgeConfig = Field(default_factory=LLMJudgeConfig)
    otel: OtelConfig = Field(default_factory=OtelConfig)
    report: ReportConfig = Field(default_factory=ReportConfig)
    run_metadata: RunMetadata = Field(default_factory=RunMetadata)

    @classmethod
    def from_file(cls, path: str | Path) -> "HarnessConfig":
        """Load from a YAML config file, then apply env-var overrides on top."""
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Config file not found: {p}")
        raw = yaml.safe_load(p.read_text()) or {}
        return cls.model_validate(raw)

    @classmethod
    def discover(cls, start_dir: str | Path | None = None) -> "HarnessConfig":
        """
        Walk up from *start_dir* (default: CWD) looking for harness.yaml.
        Falls back to pure-env-var defaults if no file is found.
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
