"""
Google ADK agent adapter.

Bridges between the harness EvalCase model and Google ADK's
Runner/Session API so ADK agents can be evaluated without any
changes to the agent code itself.

Supports:
  * ``ADKAdapter(agent=my_agent)``         — direct agent object
  * ``ADKAdapter.from_module("my.module")`` — lazy import
  * ``FactoryAdapter(factory_fn)``         — callable that returns an agent
  * Tool mocking via ``MockToolRegistry``

ADK Runner invocation flow::

    InMemorySessionService → Runner.run_async(session, new_message)
    → yields Events → extract FunctionCalls + final text
"""

from __future__ import annotations

import importlib
import logging
import time
from typing import Any, Callable

from harness.core.models import (
    AgentResponse,
    ContentPart,
    EvalCase,
    Message,
    ToolCall,
    TurnOutput,
)

logger = logging.getLogger(__name__)

# Sentinel for "adk not installed"
_ADK_AVAILABLE: bool | None = None


def _check_adk() -> bool:
    global _ADK_AVAILABLE
    if _ADK_AVAILABLE is None:
        try:
            import google.adk  # noqa: F401
            _ADK_AVAILABLE = True
        except ImportError:
            _ADK_AVAILABLE = False
    return _ADK_AVAILABLE


class ADKAdapter:
    """
    Adapter that runs an ADK ``LlmAgent`` (or any BaseAgent subclass)
    against an EvalCase and returns an ``AgentResponse``.
    """

    def __init__(
        self,
        agent: Any,
        mock_registry: Any | None = None,
        app_name: str = "harness",
    ) -> None:
        self.agent = agent
        self.mock_registry = mock_registry
        self.app_name = app_name

    @classmethod
    def from_module(
        cls,
        module_path: str,
        agent_name: str | None = None,
        mock_registry: Any | None = None,
    ) -> "ADKAdapter":
        """
        Import an ADK agent from a Python module.

        Looks for:
        1. ``agent_name`` attribute if specified
        2. An attribute named ``root_agent`` (ADK convention)
        3. Any attribute that is a ``BaseAgent`` instance
        """
        module = importlib.import_module(module_path)

        if agent_name:
            agent = getattr(module, agent_name)
        elif hasattr(module, "root_agent"):
            agent = module.root_agent
        else:
            # Search for first BaseAgent instance
            if _check_adk():
                from google.adk.agents import BaseAgent
                for attr_name in dir(module):
                    obj = getattr(module, attr_name, None)
                    if isinstance(obj, BaseAgent):
                        agent = obj
                        logger.info("Auto-discovered agent '%s' in %s", attr_name, module_path)
                        break
                else:
                    raise ValueError(
                        f"No ADK agent found in module '{module_path}'. "
                        "Set agent_name or expose 'root_agent'."
                    )
            else:
                raise ImportError(
                    "google-adk is not installed. Install with: pip install google-adk"
                )

        return cls(agent=agent, mock_registry=mock_registry)

    async def run(self, case: EvalCase) -> AgentResponse:
        """Execute the agent against all turns in an EvalCase."""
        if not _check_adk():
            raise ImportError("google-adk is not installed. Install with: pip install 'agent-test-harness[adk]'")

        from google.adk.runners import Runner
        from google.adk.sessions import InMemorySessionService
        from google.genai import types as genai_types

        app_name = case.session_input.app_name or self.app_name
        user_id = case.session_input.user_id or "harness_user"

        session_service = InMemorySessionService()
        session = await session_service.create_session(
            app_name=app_name,
            user_id=user_id,
            state=dict(case.session_input.state),
        )

        # Apply tool mocks if provided
        if self.mock_registry:
            self._apply_mocks()

        runner = Runner(
            agent=self.agent,
            app_name=app_name,
            session_service=session_service,
        )

        turns: list[TurnOutput] = []
        t_total_start = time.perf_counter()

        for turn_idx, expected_turn in enumerate(case.conversation):
            user_text = expected_turn.user_content.text
            t_turn_start = time.perf_counter()

            turn_output = TurnOutput(
                invocation_id=expected_turn.invocation_id or f"turn_{turn_idx}",
            )

            try:
                new_message = genai_types.Content(
                    role="user",
                    parts=[genai_types.Part(text=user_text)],
                )

                tool_calls: list[ToolCall] = []
                final_text_parts: list[str] = []

                async for event in runner.run_async(
                    user_id=user_id,
                    session_id=session.id,
                    new_message=new_message,
                ):
                    # Capture tool calls from function call events
                    if hasattr(event, "content") and event.content:
                        for part in event.content.parts or []:
                            if hasattr(part, "function_call") and part.function_call:
                                fc = part.function_call
                                tc = ToolCall(
                                    name=fc.name,
                                    args=dict(fc.args or {}),
                                )
                                tool_calls.append(tc)

                            elif hasattr(part, "function_response") and part.function_response:
                                fr = part.function_response
                                # Attach result to the last matching tool call
                                for tc in reversed(tool_calls):
                                    if tc.name == fr.name:
                                        tc.result = fr.response
                                        break

                            elif hasattr(part, "text") and part.text:
                                final_text_parts.append(part.text)

                    # ADK marks the final response event
                    if getattr(event, "is_final_response", lambda: False)():
                        if hasattr(event, "content") and event.content:
                            for part in event.content.parts or []:
                                if hasattr(part, "text") and part.text:
                                    final_text_parts.append(part.text)

                final_text = "".join(final_text_parts).strip()
                turn_output.tool_calls = tool_calls
                turn_output.final_response = (
                    Message(
                        role="model",
                        parts=[ContentPart.from_text(final_text)],
                    )
                    if final_text
                    else None
                )
                turn_output.raw_trace = {"turn_index": turn_idx, "session_id": session.id}

            except Exception as exc:
                logger.error("ADK agent error on turn %d of case %s: %s", turn_idx, case.eval_id, exc)
                turn_output.error = str(exc)

            turn_output.latency_ms = (time.perf_counter() - t_turn_start) * 1000
            turns.append(turn_output)

        total_latency_ms = (time.perf_counter() - t_total_start) * 1000
        return AgentResponse(
            session_id=session.id,
            turns=turns,
            total_latency_ms=total_latency_ms,
        )

    def _apply_mocks(self) -> None:
        """Replace tool functions on the agent with mocked versions."""
        if not self.mock_registry:
            return
        # ADK agents expose tools as a list; iterate and replace callable
        tools = getattr(self.agent, "tools", None) or []
        for i, tool in enumerate(tools):
            tool_name = getattr(tool, "__name__", None) or getattr(tool, "name", None)
            if tool_name and tool_name in self.mock_registry:
                mock_callable = self.mock_registry.get_callable(tool_name)
                if mock_callable:
                    tools[i] = mock_callable
                    logger.debug("Mocked tool '%s'", tool_name)


class FactoryAdapter:
    """
    Adapter that uses a callable factory to create the agent on each run.

    Useful when the agent needs fresh state per eval case.
    """

    def __init__(self, factory: Callable[[], Any]) -> None:
        self.factory = factory

    async def run(self, case: EvalCase) -> AgentResponse:
        agent = self.factory()
        adapter = ADKAdapter(agent=agent)
        return await adapter.run(case)


class HTTPAdapter:
    """
    Generic HTTP adapter for agents that expose a REST API.

    Expected request format (POST to base_url/run)::

        {
          "session_id": "...",
          "user_message": "...",
          "context": {}
        }

    Expected response format::

        {
          "response": "...",
          "tool_calls": [{"name": "...", "args": {...}, "result": ...}],
          "latency_ms": 123
        }
    """

    def __init__(
        self,
        base_url: str,
        api_key: str | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.extra_headers = extra_headers or {}

    async def run(self, case: EvalCase) -> AgentResponse:
        import httpx

        headers = {"Content-Type": "application/json", **self.extra_headers}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        turns: list[TurnOutput] = []
        session_id = case.session_input.user_id + "_" + case.eval_id

        async with httpx.AsyncClient(timeout=60.0) as client:
            for turn_idx, expected_turn in enumerate(case.conversation):
                t_start = time.perf_counter()
                payload = {
                    "session_id": session_id,
                    "user_message": expected_turn.user_content.text,
                    "context": case.session_input.state,
                }
                resp = await client.post(
                    f"{self.base_url}/run",
                    json=payload,
                    headers=headers,
                )
                resp.raise_for_status()
                data = resp.json()

                tool_calls = [
                    ToolCall(
                        name=tc["name"],
                        args=tc.get("args", {}),
                        result=tc.get("result"),
                    )
                    for tc in data.get("tool_calls", [])
                ]
                response_text = data.get("response", "")
                latency_ms = (time.perf_counter() - t_start) * 1000

                turns.append(
                    TurnOutput(
                        invocation_id=f"http_turn_{turn_idx}",
                        final_response=(
                            Message(role="model", parts=[ContentPart.from_text(response_text)])
                            if response_text
                            else None
                        ),
                        tool_calls=tool_calls,
                        latency_ms=latency_ms,
                        raw_trace=data.get("trace"),
                    )
                )

        return AgentResponse(session_id=session_id, turns=turns)
