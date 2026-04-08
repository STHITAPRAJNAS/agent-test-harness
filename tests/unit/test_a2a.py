"""
Unit + integration tests for the A2A adapter and mock server.

All tests run offline — no real remote agent or network needed.
The MockA2AServer starts an in-process HTTP server in a background thread.
"""

from __future__ import annotations

import asyncio
import json
import pytest

from harness.integrations.a2a import (
    A2AAdapter,
    A2AClient,
    A2ATask,
    A2ATaskStatus,
    AgentCard,
    TaskState,
)
from harness.mocks.a2a_server import MockA2AServer
from harness.core.models import EvalCase, EvalDataset, ExpectedTurn, Message, SessionInput
from harness.loaders.dataset import DatasetLoader


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def simple_server():
    """Start a mock A2A server with a few canned responses."""
    server = MockA2AServer(name="test-agent", supports_streaming=True)
    server.on_contains(
        "capital of france",
        respond="The capital of France is Paris.",
    )
    server.on_contains(
        "weather in london",
        respond="It's 15°C and cloudy in London.",
        tool_calls=[{"name": "get_weather", "args": {"city": "London"}, "result": {"temp": 15}}],
    )
    server.on_contains(
        "my name is",
        respond="Nice to meet you!",
    )
    server.on_contains(
        "what is my name",
        respond="I don't remember your name in this context.",
    )
    server.set_default("I'm not sure about that.")
    server.start()
    yield server
    server.stop()


@pytest.fixture
def eval_dataset():
    return DatasetLoader.load("examples/a2a_remote/evals/remote_agent.test.json")


# ---------------------------------------------------------------------------
# A2A data model tests
# ---------------------------------------------------------------------------


class TestA2AModels:
    def test_task_state_terminal(self) -> None:
        assert TaskState.COMPLETED.is_terminal
        assert TaskState.FAILED.is_terminal
        assert TaskState.CANCELED.is_terminal
        assert not TaskState.WORKING.is_terminal
        assert not TaskState.SUBMITTED.is_terminal

    def test_task_from_dict(self) -> None:
        raw = {
            "id": "task_001",
            "sessionId": "sess_1",
            "status": {
                "state": "completed",
                "message": {"role": "agent", "parts": [{"type": "text", "text": "Done!"}]},
            },
            "artifacts": [
                {"parts": [{"type": "text", "text": "The answer is 42."}], "index": 0}
            ],
        }
        task = A2ATask.from_dict(raw)
        assert task.id == "task_001"
        assert task.state == TaskState.COMPLETED
        assert task.final_text == "The answer is 42."

    def test_agent_card_streaming(self) -> None:
        card = AgentCard.from_dict({
            "name": "my-agent",
            "capabilities": {"streaming": True, "pushNotifications": False},
        })
        assert card.supports_streaming
        assert not card.supports_push_notifications


# ---------------------------------------------------------------------------
# Mock server tests
# ---------------------------------------------------------------------------


class TestMockA2AServer:
    @pytest.mark.asyncio
    async def test_agent_card(self, simple_server: MockA2AServer) -> None:
        client = A2AClient(simple_server.base_url)
        card = await client.get_agent_card()
        assert card.name == "test-agent"
        assert card.supports_streaming

    @pytest.mark.asyncio
    async def test_send_task_sync(self, simple_server: MockA2AServer) -> None:
        client = A2AClient(simple_server.base_url)
        task = await client.send_task("What is the capital of France?")
        assert task.state == TaskState.COMPLETED
        assert "Paris" in task.final_text

    @pytest.mark.asyncio
    async def test_send_task_with_tool_calls(self, simple_server: MockA2AServer) -> None:
        client = A2AClient(simple_server.base_url)
        task = await client.send_task("What is the weather in London?")
        assert task.state == TaskState.COMPLETED
        assert "London" in task.final_text
        # Tool calls should be present in metadata
        assert task.metadata.get("tool_calls")
        tc = task.metadata["tool_calls"][0]
        assert tc["name"] == "get_weather"

    @pytest.mark.asyncio
    async def test_send_task_streaming(self, simple_server: MockA2AServer) -> None:
        client = A2AClient(simple_server.base_url)
        task = await client._send_streaming_and_collect("What is the capital of France?")
        assert task.state == TaskState.COMPLETED
        assert "Paris" in task.final_text

    @pytest.mark.asyncio
    async def test_default_response(self, simple_server: MockA2AServer) -> None:
        client = A2AClient(simple_server.base_url)
        task = await client.send_task("Something completely unknown xyz123")
        assert "not sure" in task.final_text.lower()

    @pytest.mark.asyncio
    async def test_call_count(self, simple_server: MockA2AServer) -> None:
        client = A2AClient(simple_server.base_url)
        await client.send_task("capital of france")
        await client.send_task("weather in london")
        assert simple_server.call_count == 2

    @pytest.mark.asyncio
    async def test_get_task_by_id(self, simple_server: MockA2AServer) -> None:
        client = A2AClient(simple_server.base_url)
        task = await client.send_task("capital of france")
        fetched = await client.get_task(task.id)
        assert fetched.id == task.id
        assert fetched.state == TaskState.COMPLETED

    @pytest.mark.asyncio
    async def test_multi_turn_session(self, simple_server: MockA2AServer) -> None:
        """Multiple tasks sharing a sessionId should be independent requests."""
        client = A2AClient(simple_server.base_url)
        session_id = "sess_test_001"
        t1 = await client.send_task("My name is Alice.", session_id=session_id)
        t2 = await client.send_task("What is my name?", session_id=session_id)
        assert t1.session_id == session_id
        assert t2.session_id == session_id
        assert simple_server.call_count == 2


# ---------------------------------------------------------------------------
# A2A Adapter + HarnessRunner integration
# ---------------------------------------------------------------------------


class TestA2AAdapter:
    @pytest.mark.asyncio
    async def test_run_single_turn(self, simple_server: MockA2AServer) -> None:
        adapter = A2AAdapter(base_url=simple_server.base_url, verify_agent_card=True)
        case = EvalCase(
            eval_id="test_001",
            session_input=SessionInput(app_name="test", user_id="u1"),
            conversation=[
                ExpectedTurn(user_content=Message.user("What is the capital of France?"))
            ],
        )
        response = await adapter.run(case)
        assert len(response.turns) == 1
        assert response.turns[0].final_response is not None
        assert "Paris" in response.turns[0].final_response.text

    @pytest.mark.asyncio
    async def test_run_multi_turn(self, simple_server: MockA2AServer) -> None:
        adapter = A2AAdapter(base_url=simple_server.base_url, verify_agent_card=False)
        case = EvalCase(
            eval_id="test_002",
            session_input=SessionInput(app_name="test", user_id="u1"),
            conversation=[
                ExpectedTurn(user_content=Message.user("My name is Alice.")),
                ExpectedTurn(user_content=Message.user("What is my name?")),
            ],
        )
        response = await adapter.run(case)
        assert len(response.turns) == 2
        # All turns share a session ID
        assert response.session_id is not None

    @pytest.mark.asyncio
    async def test_tool_calls_extracted(self, simple_server: MockA2AServer) -> None:
        adapter = A2AAdapter(base_url=simple_server.base_url, verify_agent_card=False)
        case = EvalCase(
            eval_id="test_003",
            session_input=SessionInput(app_name="test", user_id="u1"),
            conversation=[
                ExpectedTurn(user_content=Message.user("What is the weather in London?"))
            ],
        )
        response = await adapter.run(case)
        turn = response.turns[0]
        assert len(turn.tool_calls) == 1
        assert turn.tool_calls[0].name == "get_weather"
        assert turn.tool_calls[0].args == {"city": "London"}

    @pytest.mark.asyncio
    async def test_latency_recorded(self, simple_server: MockA2AServer) -> None:
        adapter = A2AAdapter(base_url=simple_server.base_url, verify_agent_card=False)
        case = EvalCase(
            eval_id="test_004",
            session_input=SessionInput(app_name="test", user_id="u1"),
            conversation=[ExpectedTurn(user_content=Message.user("Hello"))],
        )
        response = await adapter.run(case)
        assert response.turns[0].latency_ms is not None
        assert response.turns[0].latency_ms >= 0


class TestA2AFullHarness:
    """
    End-to-end test: harness runner + mock A2A server + evaluators.
    No real agent or LLM needed.
    """

    @pytest.mark.asyncio
    async def test_harness_run_against_mock_a2a(
        self, simple_server: MockA2AServer, eval_dataset: EvalDataset
    ) -> None:
        from harness.core.config import HarnessConfig, RunnerConfig, EvaluatorConfig, ReportConfig
        from harness.core.runner import HarnessRunner

        cfg = HarnessConfig(
            runner=RunnerConfig(num_runs=1, max_concurrency=2),
            evaluators=EvaluatorConfig(
                tool_trajectory=True,
                tool_trajectory_threshold=0.5,  # lenient for mock
                response_similarity=True,
                response_similarity_threshold=0.3,
                llm_response_quality=False,
            ),
            report=ReportConfig(formats=["json"], output_dir="./eval-results/a2a-test"),
        )

        runner = HarnessRunner(cfg)
        runner.set_a2a_agent(simple_server.base_url, verify_agent_card=True)

        report = await runner.run(eval_dataset)
        assert report.eval_run.total_cases == 3
        # Mock returns sensible responses so basic cases should pass
        assert report.eval_run.avg_score > 0.0

    @pytest.mark.asyncio
    async def test_a2a_eval_dataset_loads(self, eval_dataset: EvalDataset) -> None:
        assert len(eval_dataset) == 3
        assert any(c.is_multi_turn for c in eval_dataset.eval_cases)
        assert any("tool-use" in c.tags for c in eval_dataset.eval_cases)
