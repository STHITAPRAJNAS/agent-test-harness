"""
Agent Test Harness — enterprise-grade evaluation framework for AI agent applications.

Primary targets:
  - Google ADK (Agent Development Kit) agents
  - Any LLM-based agent that exposes tool calls and a final response

Quick start::

    from harness import HarnessRunner, EvalDataset

    dataset = EvalDataset.from_file("my_evals.test.json")
    runner  = HarnessRunner.from_config("harness.yaml")
    report  = await runner.run(dataset)
    print(report.summary())
"""

from harness.core.models import (
    AgentResponse,
    EvalCase,
    EvalDataset,
    EvalResult,
    EvalRun,
    HarnessReport,
    ToolCall,
    TurnInput,
    TurnOutput,
)
from harness.core.runner import HarnessRunner
from harness.core.config import HarnessConfig

__all__ = [
    "HarnessRunner",
    "HarnessConfig",
    "EvalDataset",
    "EvalCase",
    "EvalRun",
    "EvalResult",
    "HarnessReport",
    "AgentResponse",
    "ToolCall",
    "TurnInput",
    "TurnOutput",
]

__version__ = "0.1.0"
