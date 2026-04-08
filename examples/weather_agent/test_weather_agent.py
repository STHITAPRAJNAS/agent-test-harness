"""
Pytest integration test for the weather agent.

Run:  pytest examples/weather_agent/test_weather_agent.py -v

These tests use the harness with mock tools so no real ADK/LLM calls
are needed — perfect for CI/CD pipelines.
"""

from __future__ import annotations

import pytest

from harness import EvalDataset, HarnessRunner, HarnessConfig
from harness.core.config import AgentConfig, EvaluatorConfig, RunnerConfig, ReportConfig
from harness.core.models import AgentResponse, ContentPart, Message, ToolCall, TurnOutput
from harness.evaluators.trajectory import TrajectoryEvaluator
from harness.evaluators.response import ResponseSimilarityEvaluator
from harness.loaders.dataset import DatasetLoader
from harness.mocks.tool_mock import MockToolRegistry


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def weather_dataset() -> EvalDataset:
    return DatasetLoader.load("examples/weather_agent/evals/weather_basic.test.json")


@pytest.fixture
def smoke_dataset() -> EvalDataset:
    return DatasetLoader.load("examples/weather_agent/evals/weather_smoke.csv")


@pytest.fixture
def mock_tools() -> MockToolRegistry:
    registry = MockToolRegistry()
    registry.add(
        "get_current_weather",
        returns={
            "city": "London", "temperature": 15, "condition": "cloudy",
            "humidity": 75, "wind_speed": 20, "unit": "°C",
        },
    )
    registry.add(
        "get_weather_forecast",
        returns={
            "city": "Sydney",
            "forecast": [
                {"day": 1, "condition": "sunny", "high": 28, "low": 18},
                {"day": 2, "condition": "cloudy", "high": 25, "low": 16},
                {"day": 3, "condition": "rainy", "high": 20, "low": 14},
            ],
        },
    )
    return registry


@pytest.fixture
def harness_config() -> HarnessConfig:
    """Harness config for unit tests — no real LLM calls."""
    return HarnessConfig(
        runner=RunnerConfig(num_runs=1, max_concurrency=2, case_timeout_s=30.0),
        evaluators=EvaluatorConfig(
            tool_trajectory=True,
            tool_trajectory_threshold=1.0,
            response_similarity=True,
            response_similarity_threshold=0.5,
            # No LLM-judged evaluators in unit tests
            llm_response_quality=False,
            safety=False,
        ),
        report=ReportConfig(formats=["console", "json"], output_dir="./eval-results/test"),
    )


# ---------------------------------------------------------------------------
# Dataset loading tests
# ---------------------------------------------------------------------------


class TestDatasetLoading:
    def test_load_test_json(self, weather_dataset: EvalDataset) -> None:
        assert len(weather_dataset) == 5
        assert weather_dataset.eval_set_id == "weather_agent_basic"

    def test_load_csv(self, smoke_dataset: EvalDataset) -> None:
        assert len(smoke_dataset) == 5

    def test_load_yaml(self) -> None:
        ds = DatasetLoader.load("examples/weather_agent/evals/weather_llm_judge.yaml")
        assert len(ds) == 3

    def test_multi_turn_case(self, weather_dataset: EvalDataset) -> None:
        multi = next(c for c in weather_dataset.eval_cases if c.is_multi_turn)
        assert multi.num_turns == 2
        assert multi.eval_id == "weather_004"

    def test_filter_by_tag(self, weather_dataset: EvalDataset) -> None:
        smoke_cases = weather_dataset.filter_by_tag("smoke")
        assert len(smoke_cases) == 2  # weather_001 and weather_003


# ---------------------------------------------------------------------------
# Evaluator unit tests
# ---------------------------------------------------------------------------


class TestTrajectoryEvaluator:
    @pytest.fixture
    def evaluator(self) -> TrajectoryEvaluator:
        return TrajectoryEvaluator(threshold=1.0, match_mode="in_order")

    @pytest.mark.asyncio
    async def test_exact_match_passes(
        self, evaluator: TrajectoryEvaluator, weather_dataset: EvalDataset
    ) -> None:
        from harness.core.models import ExpectedToolUse

        case = weather_dataset.eval_cases[0]
        expected_turn = case.conversation[0]
        actual_turn = TurnOutput(
            invocation_id="test",
            tool_calls=[ToolCall(name="get_current_weather", args={"city": "London"})],
            final_response=Message.assistant("It's 15°C and cloudy."),
        )
        scores = await evaluator.evaluate_turn(0, actual_turn, expected_turn, case)
        assert scores[0].value == 1.0
        assert scores[0].passed

    @pytest.mark.asyncio
    async def test_wrong_tool_fails(
        self, evaluator: TrajectoryEvaluator, weather_dataset: EvalDataset
    ) -> None:
        case = weather_dataset.eval_cases[0]
        expected_turn = case.conversation[0]
        actual_turn = TurnOutput(
            invocation_id="test",
            tool_calls=[ToolCall(name="get_weather_forecast", args={"city": "London"})],
            final_response=Message.assistant("Here's the forecast."),
        )
        scores = await evaluator.evaluate_turn(0, actual_turn, expected_turn, case)
        assert scores[0].value < 1.0
        assert not scores[0].passed

    @pytest.mark.asyncio
    async def test_no_expected_tools_skips(
        self, evaluator: TrajectoryEvaluator, weather_dataset: EvalDataset
    ) -> None:
        from harness.core.models import ExpectedTurn

        case = weather_dataset.eval_cases[0]
        expected_turn = ExpectedTurn(
            user_content=Message.user("Hello"),
            tool_uses=[],  # No expected tools
        )
        actual_turn = TurnOutput(invocation_id="test", tool_calls=[])
        scores = await evaluator.evaluate_turn(0, actual_turn, expected_turn, case)
        assert scores[0].value == 1.0  # Skip → pass


class TestResponseSimilarityEvaluator:
    @pytest.fixture
    def evaluator(self) -> ResponseSimilarityEvaluator:
        return ResponseSimilarityEvaluator(threshold=0.5, metric="rouge1")

    @pytest.mark.asyncio
    async def test_high_similarity_passes(
        self, evaluator: ResponseSimilarityEvaluator, weather_dataset: EvalDataset
    ) -> None:
        case = weather_dataset.eval_cases[0]
        expected_turn = case.conversation[0]
        actual_turn = TurnOutput(
            invocation_id="test",
            final_response=Message.assistant(
                "The current weather in London is 15°C and cloudy with high humidity."
            ),
        )
        scores = await evaluator.evaluate_turn(0, actual_turn, expected_turn, case)
        assert scores[0].value >= 0.5

    @pytest.mark.asyncio
    async def test_no_response_fails(
        self, evaluator: ResponseSimilarityEvaluator, weather_dataset: EvalDataset
    ) -> None:
        case = weather_dataset.eval_cases[0]
        expected_turn = case.conversation[0]
        actual_turn = TurnOutput(invocation_id="test", final_response=None)
        scores = await evaluator.evaluate_turn(0, actual_turn, expected_turn, case)
        assert scores[0].value == 0.0
        assert not scores[0].passed


# ---------------------------------------------------------------------------
# Mock tool tests
# ---------------------------------------------------------------------------


class TestMockToolRegistry:
    @pytest.mark.asyncio
    async def test_basic_mock(self, mock_tools: MockToolRegistry) -> None:
        result = await mock_tools["get_current_weather"].call(city="London")
        assert result["temperature"] == 15
        assert result["condition"] == "cloudy"

    @pytest.mark.asyncio
    async def test_arg_specific_override(self) -> None:
        from harness.mocks.tool_mock import MockToolRegistry

        registry = MockToolRegistry()
        tool = registry.add("search", returns={"results": ["default"]})
        tool.on(args={"query": "python"}, returns={"results": ["python_result"]})

        result_default = await tool.call(query="java")
        result_specific = await tool.call(query="python")

        assert result_default == {"results": ["default"]}
        assert result_specific == {"results": ["python_result"]}

    def test_assert_called_with(self, mock_tools: MockToolRegistry) -> None:
        import asyncio
        asyncio.run(mock_tools["get_current_weather"].call(city="London"))
        mock_tools["get_current_weather"].assert_called_with(city="London")

    def test_assert_not_called(self, mock_tools: MockToolRegistry) -> None:
        # forecast tool not called yet
        mock_tools["get_weather_forecast"].assert_not_called()


# ---------------------------------------------------------------------------
# End-to-end harness test with a stub adapter
# ---------------------------------------------------------------------------


class TestHarnessRunnerWithStubAgent:
    """
    Tests the full runner pipeline using a stub agent adapter.
    No real ADK or LLM calls needed.
    """

    @pytest.mark.asyncio
    async def test_run_produces_report(
        self, weather_dataset: EvalDataset, harness_config: HarnessConfig
    ) -> None:
        from harness.core.models import EvalCase

        class StubAdapter:
            async def run(self, case: EvalCase) -> AgentResponse:
                turns = []
                for turn in case.conversation:
                    expected_tools = turn.tool_uses
                    tool_calls = [
                        ToolCall(name=t.name, args=t.args or {}, result={"data": "mock"})
                        for t in expected_tools
                    ]
                    response_text = (
                        turn.final_response.text if turn.final_response else "Here is the weather."
                    )
                    turns.append(
                        TurnOutput(
                            invocation_id=turn.invocation_id or "stub",
                            tool_calls=tool_calls,
                            final_response=Message.assistant(response_text),
                        )
                    )
                return AgentResponse(turns=turns)

        runner = HarnessRunner(harness_config)
        runner._agent_adapter = StubAdapter()

        # Only run smoke cases for speed
        smoke_dataset = weather_dataset.filter_by_tag("smoke")
        report = await runner.run(smoke_dataset)

        assert report.eval_run.total_cases == 2
        assert report.eval_run.pass_rate == 1.0
        assert report.eval_run.avg_score > 0.0

    @pytest.mark.asyncio
    async def test_failing_case_detected(
        self, weather_dataset: EvalDataset, harness_config: HarnessConfig
    ) -> None:
        from harness.core.models import EvalCase

        class BadAdapter:
            """Agent that always calls the wrong tool."""

            async def run(self, case: EvalCase) -> AgentResponse:
                turns = []
                for turn in case.conversation:
                    turns.append(
                        TurnOutput(
                            invocation_id="bad",
                            tool_calls=[
                                ToolCall(name="wrong_tool", args={}, result="nothing")
                            ],
                            final_response=Message.assistant("I have no idea."),
                        )
                    )
                return AgentResponse(turns=turns)

        runner = HarnessRunner(harness_config)
        runner._agent_adapter = BadAdapter()

        single_case = weather_dataset.filter_by_ids(["weather_001"])
        report = await runner.run(single_case)

        assert report.eval_run.failed_cases >= 1
