"""Unit tests for core data models."""

from __future__ import annotations

import pytest
from harness.core.models import (
    AgentResponse,
    ContentPart,
    EvalCase,
    EvalDataset,
    EvalResult,
    EvalRun,
    EvalStatus,
    ExpectedTurn,
    Message,
    MetricScore,
    SessionInput,
    ToolCall,
    TurnOutput,
    TurnResult,
)


class TestMessage:
    def test_user_factory(self) -> None:
        m = Message.user("Hello")
        assert m.role == "user"
        assert m.text == "Hello"

    def test_assistant_factory(self) -> None:
        m = Message.assistant("Hi there")
        assert m.role == "model"
        assert m.text == "Hi there"

    def test_text_concatenation(self) -> None:
        m = Message(
            role="model",
            parts=[ContentPart.from_text("Hello "), ContentPart.from_text("World")],
        )
        assert m.text == "Hello World"


class TestToolCall:
    def test_succeeded(self) -> None:
        tc = ToolCall(name="my_tool", args={"x": 1}, result="ok")
        assert tc.succeeded

    def test_failed(self) -> None:
        tc = ToolCall(name="my_tool", args={}, error="Timeout")
        assert not tc.succeeded


class TestTurnOutput:
    def test_tool_names(self) -> None:
        turn = TurnOutput(
            invocation_id="t1",
            tool_calls=[
                ToolCall(name="tool_a", args={}),
                ToolCall(name="tool_b", args={}),
            ],
        )
        assert turn.tool_names == ["tool_a", "tool_b"]


class TestAgentResponse:
    def test_final_turn(self) -> None:
        resp = AgentResponse(
            turns=[
                TurnOutput(invocation_id="t1"),
                TurnOutput(invocation_id="t2"),
            ]
        )
        assert resp.final_turn.invocation_id == "t2"

    def test_all_tool_calls(self) -> None:
        resp = AgentResponse(
            turns=[
                TurnOutput(invocation_id="t1", tool_calls=[ToolCall(name="a", args={})]),
                TurnOutput(invocation_id="t2", tool_calls=[ToolCall(name="b", args={})]),
            ]
        )
        assert len(resp.all_tool_calls) == 2


class TestMetricScore:
    def test_passed_when_above_threshold(self) -> None:
        ms = MetricScore(name="test", value=0.9, threshold=0.8)
        assert ms.passed

    def test_failed_when_below_threshold(self) -> None:
        ms = MetricScore(name="test", value=0.5, threshold=0.8)
        assert not ms.passed

    def test_no_threshold_always_passes(self) -> None:
        ms = MetricScore(name="test", value=0.0, threshold=0.0)
        assert ms.passed


class TestEvalCase:
    def test_is_multi_turn(self) -> None:
        case = EvalCase(
            conversation=[
                ExpectedTurn(user_content=Message.user("Turn 1")),
                ExpectedTurn(user_content=Message.user("Turn 2")),
            ]
        )
        assert case.is_multi_turn
        assert case.num_turns == 2

    def test_single_turn(self) -> None:
        case = EvalCase(
            conversation=[ExpectedTurn(user_content=Message.user("Hello"))]
        )
        assert not case.is_multi_turn


class TestEvalDataset:
    def test_filter_by_tag(self) -> None:
        ds = EvalDataset(
            eval_cases=[
                EvalCase(eval_id="a", tags=["smoke"], conversation=[]),
                EvalCase(eval_id="b", tags=["regression"], conversation=[]),
                EvalCase(eval_id="c", tags=["smoke", "regression"], conversation=[]),
            ]
        )
        smoke = ds.filter_by_tag("smoke")
        assert len(smoke) == 2
        assert all("smoke" in c.tags for c in smoke.eval_cases)

    def test_filter_by_ids(self) -> None:
        ds = EvalDataset(
            eval_cases=[
                EvalCase(eval_id="id1", conversation=[]),
                EvalCase(eval_id="id2", conversation=[]),
                EvalCase(eval_id="id3", conversation=[]),
            ]
        )
        filtered = ds.filter_by_ids(["id1", "id3"])
        assert len(filtered) == 2


class TestEvalRun:
    def test_pass_rate(self) -> None:
        from harness.core.models import AgentResponse

        def make_result(passed: bool) -> EvalResult:
            r = EvalResult(
                eval_case_id="x",
                agent_response=AgentResponse(),
                turn_results=[
                    TurnResult(
                        invocation_id="t",
                        turn_index=0,
                        actual_output=TurnOutput(invocation_id="t"),
                        metric_scores=[
                            MetricScore(name="m", value=1.0 if passed else 0.0, threshold=0.8)
                        ],
                    )
                ],
            )
            return r

        run = EvalRun(
            dataset_id="test",
            status=EvalStatus.COMPLETED,
            results=[make_result(True), make_result(True), make_result(False)],
        )
        assert run.total_cases == 3
        assert run.passed_cases == 2
        assert abs(run.pass_rate - 2 / 3) < 0.001
