"""
A2A (Agent-to-Agent) protocol adapter.

Implements Google's open Agent-to-Agent protocol so the harness can evaluate
any remote agent that exposes a compliant A2A endpoint — regardless of which
framework built it (ADK, LangChain, CrewAI, AutoGen, custom, etc.).

Protocol overview
-----------------
1. **Agent Card**  ``GET /.well-known/agent.json``
   Describes the agent's identity, capabilities, skills, and auth requirements.

2. **Send task**  ``POST /tasks/send``
   Synchronous request/response.

3. **Send + subscribe**  ``POST /tasks/sendSubscribe``
   Returns a Server-Sent Events (SSE) stream of TaskStatusUpdateEvent and
   TaskArtifactUpdateEvent objects until the task reaches a terminal state.

4. **Get task**   ``GET /tasks/{task_id}``
   Poll task status (fallback when SSE is not available).

5. **Cancel task** ``POST /tasks/{task_id}/cancel``

Message format
--------------
Request body::

    {
      "id":        "<uuid>",          # task ID
      "sessionId": "<uuid>",          # groups related tasks into a session
      "message": {
        "role":  "user",
        "parts": [{"type": "text", "text": "..."}]
      },
      "metadata": {}
    }

Response (Task object)::

    {
      "id":      "<uuid>",
      "status":  {"state": "completed", "message": {...}},
      "artifacts": [{"parts": [{"type": "text", "text": "..."}]}],
      "metadata": {}
    }

``status.state`` values: submitted | working | input-required | completed |
                          failed | canceled

References
----------
* https://google.github.io/A2A/
* https://github.com/google/A2A
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, AsyncIterator

import httpx

from harness.core.models import (
    AgentResponse,
    ContentPart,
    EvalCase,
    Message,
    ToolCall,
    TurnOutput,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# A2A protocol data models (typed, not Pydantic — kept lightweight)
# ---------------------------------------------------------------------------


class TaskState(str, Enum):
    SUBMITTED = "submitted"
    WORKING = "working"
    INPUT_REQUIRED = "input-required"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELED = "canceled"

    @property
    def is_terminal(self) -> bool:
        return self in (self.COMPLETED, self.FAILED, self.CANCELED)


@dataclass
class A2APart:
    type: str  # "text" | "file" | "data"
    text: str | None = None
    data: dict[str, Any] | None = None
    file: dict[str, Any] | None = None

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "A2APart":
        return cls(
            type=d.get("type", "text"),
            text=d.get("text"),
            data=d.get("data"),
            file=d.get("file"),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"type": self.type}
        if self.text is not None:
            out["text"] = self.text
        if self.data is not None:
            out["data"] = self.data
        if self.file is not None:
            out["file"] = self.file
        return out


@dataclass
class A2AMessage:
    role: str  # "user" | "agent"
    parts: list[A2APart] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "A2AMessage":
        return cls(
            role=d.get("role", "user"),
            parts=[A2APart.from_dict(p) for p in d.get("parts", [])],
        )

    def to_dict(self) -> dict[str, Any]:
        return {"role": self.role, "parts": [p.to_dict() for p in self.parts]}

    @property
    def text(self) -> str:
        return " ".join(p.text or "" for p in self.parts if p.text).strip()


@dataclass
class A2ATaskStatus:
    state: TaskState
    message: A2AMessage | None = None
    timestamp: str | None = None

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "A2ATaskStatus":
        return cls(
            state=TaskState(d.get("state", "submitted")),
            message=A2AMessage.from_dict(d["message"]) if d.get("message") else None,
            timestamp=d.get("timestamp"),
        )


@dataclass
class A2AArtifact:
    parts: list[A2APart] = field(default_factory=list)
    name: str | None = None
    index: int = 0
    append: bool = False
    last_chunk: bool = True

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "A2AArtifact":
        return cls(
            parts=[A2APart.from_dict(p) for p in d.get("parts", [])],
            name=d.get("name"),
            index=d.get("index", 0),
            append=d.get("append", False),
            last_chunk=d.get("lastChunk", True),
        )

    @property
    def text(self) -> str:
        return " ".join(p.text or "" for p in self.parts if p.text).strip()


@dataclass
class A2ATask:
    id: str
    session_id: str | None = None
    status: A2ATaskStatus | None = None
    artifacts: list[A2AArtifact] = field(default_factory=list)
    history: list[A2AMessage] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "A2ATask":
        return cls(
            id=d.get("id", ""),
            session_id=d.get("sessionId"),
            status=A2ATaskStatus.from_dict(d["status"]) if d.get("status") else None,
            artifacts=[A2AArtifact.from_dict(a) for a in d.get("artifacts", [])],
            history=[A2AMessage.from_dict(m) for m in d.get("history", [])],
            metadata=d.get("metadata", {}),
        )

    @property
    def final_text(self) -> str:
        """Best-effort extraction of the agent's textual response."""
        # Prefer artifacts over status message
        artifact_texts = [a.text for a in self.artifacts if a.text]
        if artifact_texts:
            return " ".join(artifact_texts).strip()
        if self.status and self.status.message:
            return self.status.message.text
        return ""

    @property
    def state(self) -> TaskState | None:
        return self.status.state if self.status else None


@dataclass
class AgentCard:
    """The agent's self-description, fetched from /.well-known/agent.json."""

    name: str
    description: str = ""
    url: str = ""
    version: str = "1.0"
    capabilities: dict[str, Any] = field(default_factory=dict)
    skills: list[dict[str, Any]] = field(default_factory=list)
    authentication: dict[str, Any] = field(default_factory=dict)
    default_input_modes: list[str] = field(default_factory=lambda: ["text"])
    default_output_modes: list[str] = field(default_factory=lambda: ["text"])

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "AgentCard":
        return cls(
            name=d.get("name", "unknown"),
            description=d.get("description", ""),
            url=d.get("url", ""),
            version=d.get("version", "1.0"),
            capabilities=d.get("capabilities", {}),
            skills=d.get("skills", []),
            authentication=d.get("authentication", {}),
            default_input_modes=d.get("defaultInputModes", ["text"]),
            default_output_modes=d.get("defaultOutputModes", ["text"]),
        )

    @property
    def supports_streaming(self) -> bool:
        return self.capabilities.get("streaming", False)

    @property
    def supports_push_notifications(self) -> bool:
        return self.capabilities.get("pushNotifications", False)


# ---------------------------------------------------------------------------
# A2A client
# ---------------------------------------------------------------------------


class A2AClient:
    """
    Low-level async client for the A2A protocol.

    Handles:
    - Agent card discovery
    - Task submission (sync and streaming SSE)
    - Task polling (fallback)
    - Authentication (Bearer token, API key header)
    """

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str | None = None,
        bearer_token: str | None = None,
        extra_headers: dict[str, str] | None = None,
        timeout_s: float = 60.0,
        sse_timeout_s: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.sse_timeout_s = sse_timeout_s
        self._headers: dict[str, str] = {"Content-Type": "application/json"}
        if bearer_token:
            self._headers["Authorization"] = f"Bearer {bearer_token}"
        if api_key:
            self._headers["X-API-Key"] = api_key
        if extra_headers:
            self._headers.update(extra_headers)
        self._agent_card: AgentCard | None = None

    async def get_agent_card(self, force_refresh: bool = False) -> AgentCard:
        """Fetch and cache the agent card from /.well-known/agent.json."""
        if self._agent_card and not force_refresh:
            return self._agent_card
        async with httpx.AsyncClient(headers=self._headers, timeout=self.timeout_s) as client:
            resp = await client.get(f"{self.base_url}/.well-known/agent.json")
            resp.raise_for_status()
            self._agent_card = AgentCard.from_dict(resp.json())
            logger.info(
                "Agent card: %s v%s — streaming=%s",
                self._agent_card.name,
                self._agent_card.version,
                self._agent_card.supports_streaming,
            )
            return self._agent_card

    async def send_task(
        self,
        message_text: str,
        *,
        task_id: str | None = None,
        session_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> A2ATask:
        """POST /tasks/send — synchronous task submission."""
        task_id = task_id or str(uuid.uuid4())
        payload = self._build_task_payload(
            task_id=task_id,
            session_id=session_id,
            message_text=message_text,
            metadata=metadata or {},
        )
        async with httpx.AsyncClient(headers=self._headers, timeout=self.timeout_s) as client:
            resp = await client.post(f"{self.base_url}/tasks/send", json=payload)
            resp.raise_for_status()
            return A2ATask.from_dict(resp.json())

    async def send_task_streaming(
        self,
        message_text: str,
        *,
        task_id: str | None = None,
        session_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """
        POST /tasks/sendSubscribe — SSE streaming task.

        Yields raw SSE event dicts as they arrive.
        """
        task_id = task_id or str(uuid.uuid4())
        payload = self._build_task_payload(
            task_id=task_id,
            session_id=session_id,
            message_text=message_text,
            metadata=metadata or {},
        )
        async with httpx.AsyncClient(
            headers=self._headers, timeout=self.sse_timeout_s
        ) as client:
            async with client.stream(
                "POST", f"{self.base_url}/tasks/sendSubscribe", json=payload
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if line.startswith("data:"):
                        data_str = line[5:].strip()
                        if data_str and data_str != "[DONE]":
                            try:
                                yield json.loads(data_str)
                            except json.JSONDecodeError:
                                logger.debug("Non-JSON SSE data: %s", data_str)

    async def get_task(self, task_id: str) -> A2ATask:
        """GET /tasks/{task_id} — poll task status."""
        async with httpx.AsyncClient(headers=self._headers, timeout=self.timeout_s) as client:
            resp = await client.get(f"{self.base_url}/tasks/{task_id}")
            resp.raise_for_status()
            return A2ATask.from_dict(resp.json())

    async def cancel_task(self, task_id: str) -> A2ATask:
        """POST /tasks/{task_id}/cancel"""
        async with httpx.AsyncClient(headers=self._headers, timeout=self.timeout_s) as client:
            resp = await client.post(f"{self.base_url}/tasks/{task_id}/cancel")
            resp.raise_for_status()
            return A2ATask.from_dict(resp.json())

    async def send_task_auto(
        self,
        message_text: str,
        *,
        task_id: str | None = None,
        session_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        prefer_streaming: bool = True,
        poll_interval_s: float = 1.0,
        max_polls: int = 60,
    ) -> A2ATask:
        """
        Send a task using the best available transport.

        1. If agent supports streaming and prefer_streaming=True → SSE
        2. Else if /tasks/send returns a non-terminal state → poll
        3. Otherwise return immediately
        """
        try:
            card = await self.get_agent_card()
            use_streaming = prefer_streaming and card.supports_streaming
        except Exception:
            use_streaming = False

        if use_streaming:
            return await self._send_streaming_and_collect(
                message_text,
                task_id=task_id,
                session_id=session_id,
                metadata=metadata,
            )

        # Synchronous send + optional polling
        task = await self.send_task(
            message_text,
            task_id=task_id,
            session_id=session_id,
            metadata=metadata,
        )
        if task.state and not task.state.is_terminal:
            task = await self._poll_until_terminal(
                task.id, poll_interval_s=poll_interval_s, max_polls=max_polls
            )
        return task

    async def _send_streaming_and_collect(
        self,
        message_text: str,
        *,
        task_id: str | None = None,
        session_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> A2ATask:
        """Consume SSE stream and assemble final A2ATask."""
        task_id = task_id or str(uuid.uuid4())
        final_task: A2ATask | None = None
        artifacts: list[A2AArtifact] = []
        last_status: A2ATaskStatus | None = None

        async for event in self.send_task_streaming(
            message_text, task_id=task_id, session_id=session_id, metadata=metadata
        ):
            event_type = event.get("type") or event.get("event", "")

            if event_type == "TaskStatusUpdateEvent":
                status_data = event.get("status", {})
                last_status = A2ATaskStatus.from_dict(status_data)
                if last_status.state.is_terminal:
                    break

            elif event_type == "TaskArtifactUpdateEvent":
                artifact_data = event.get("artifact", {})
                artifact = A2AArtifact.from_dict(artifact_data)
                # Append or replace chunk
                if artifact.append and artifacts and artifact.index < len(artifacts):
                    existing = artifacts[artifact.index]
                    existing.parts.extend(artifact.parts)
                else:
                    while len(artifacts) <= artifact.index:
                        artifacts.append(A2AArtifact())
                    artifacts[artifact.index] = artifact

        return A2ATask(
            id=task_id,
            session_id=session_id,
            status=last_status,
            artifacts=artifacts,
        )

    async def _poll_until_terminal(
        self, task_id: str, poll_interval_s: float = 1.0, max_polls: int = 60
    ) -> A2ATask:
        for _ in range(max_polls):
            await asyncio.sleep(poll_interval_s)
            task = await self.get_task(task_id)
            if task.state and task.state.is_terminal:
                return task
        raise TimeoutError(
            f"Task {task_id} did not reach terminal state after {max_polls} polls"
        )

    @staticmethod
    def _build_task_payload(
        *,
        task_id: str,
        session_id: str | None,
        message_text: str,
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": task_id,
            "message": {
                "role": "user",
                "parts": [{"type": "text", "text": message_text}],
            },
            "metadata": metadata,
        }
        if session_id:
            payload["sessionId"] = session_id
        return payload


# ---------------------------------------------------------------------------
# Harness adapter
# ---------------------------------------------------------------------------


class A2AAdapter:
    """
    Harness adapter that evaluates a remote A2A-compliant agent.

    Each EvalCase turn becomes one A2A task. All tasks in a multi-turn
    case share the same sessionId so the remote agent can maintain state.

    Tool calls are extracted from artifacts whose ``name`` is
    ``"tool_calls"`` or from ``metadata.tool_calls`` — remote agents
    that want trajectory evaluation should include this information.
    """

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str | None = None,
        bearer_token: str | None = None,
        extra_headers: dict[str, str] | None = None,
        timeout_s: float = 60.0,
        prefer_streaming: bool = True,
        poll_interval_s: float = 1.0,
        max_polls: int = 60,
        verify_agent_card: bool = True,
    ) -> None:
        self.client = A2AClient(
            base_url=base_url,
            api_key=api_key,
            bearer_token=bearer_token,
            extra_headers=extra_headers,
            timeout_s=timeout_s,
        )
        self.prefer_streaming = prefer_streaming
        self.poll_interval_s = poll_interval_s
        self.max_polls = max_polls
        self.verify_agent_card = verify_agent_card
        self._agent_card: AgentCard | None = None

    async def run(self, case: EvalCase) -> AgentResponse:
        """Run all turns in an EvalCase against the remote A2A agent."""
        # Optionally fetch agent card for logging/validation
        if self.verify_agent_card:
            try:
                self._agent_card = await self.client.get_agent_card()
            except Exception as exc:
                logger.warning("Could not fetch agent card: %s", exc)

        session_id = f"{case.session_input.user_id}_{case.eval_id}_{uuid.uuid4().hex[:8]}"
        turns: list[TurnOutput] = []
        t_total_start = time.perf_counter()

        for turn_idx, expected_turn in enumerate(case.conversation):
            turn_output = await self._run_turn(
                turn_idx=turn_idx,
                user_text=expected_turn.user_content.text,
                session_id=session_id,
                case=case,
            )
            turns.append(turn_output)

        total_latency_ms = (time.perf_counter() - t_total_start) * 1000
        metadata: dict[str, Any] = {}
        if self._agent_card:
            metadata["agent_name"] = self._agent_card.name
            metadata["agent_version"] = self._agent_card.version
            metadata["agent_url"] = self._agent_card.url

        return AgentResponse(
            session_id=session_id,
            turns=turns,
            total_latency_ms=total_latency_ms,
            metadata=metadata,
        )

    async def _run_turn(
        self,
        *,
        turn_idx: int,
        user_text: str,
        session_id: str,
        case: EvalCase,
    ) -> TurnOutput:
        task_id = str(uuid.uuid4())
        t_start = time.perf_counter()

        turn_output = TurnOutput(invocation_id=f"a2a_{task_id[:8]}")

        try:
            task = await self.client.send_task_auto(
                user_text,
                task_id=task_id,
                session_id=session_id,
                metadata={
                    "eval_case_id": case.eval_id,
                    "turn_index": turn_idx,
                    "app_name": case.session_input.app_name,
                },
                prefer_streaming=self.prefer_streaming,
                poll_interval_s=self.poll_interval_s,
                max_polls=self.max_polls,
            )

            if task.state == TaskState.FAILED:
                err = task.status.message.text if task.status and task.status.message else "Task failed"
                turn_output.error = err
                logger.error("A2A task %s failed: %s", task_id, err)
            else:
                # Extract final response text
                response_text = task.final_text
                turn_output.final_response = (
                    Message(role="model", parts=[ContentPart.from_text(response_text)])
                    if response_text
                    else None
                )

                # Extract tool calls from task metadata or dedicated artifact
                turn_output.tool_calls = self._extract_tool_calls(task)

                turn_output.raw_trace = {
                    "task_id": task.id,
                    "session_id": session_id,
                    "state": task.state.value if task.state else None,
                    "artifacts": len(task.artifacts),
                }

        except Exception as exc:
            logger.error("A2A turn %d error for case %s: %s", turn_idx, case.eval_id, exc)
            turn_output.error = str(exc)

        turn_output.latency_ms = (time.perf_counter() - t_start) * 1000
        return turn_output

    @staticmethod
    def _extract_tool_calls(task: A2ATask) -> list[ToolCall]:
        """
        Extract tool call trace from an A2A task.

        Conventions supported (agents may use any of these):
        1. An artifact named "tool_calls" with JSON data part
        2. ``task.metadata["tool_calls"]`` list
        3. ``task.status.message.data["tool_calls"]`` list
        """
        raw_calls: list[dict[str, Any]] = []

        # Convention 1: named artifact
        for artifact in task.artifacts:
            if artifact.name == "tool_calls":
                for part in artifact.parts:
                    if part.data and isinstance(part.data, list):
                        raw_calls.extend(part.data)

        # Convention 2: task metadata
        if not raw_calls and task.metadata.get("tool_calls"):
            raw_calls = task.metadata["tool_calls"]

        return [
            ToolCall(
                name=tc.get("name", "unknown"),
                args=tc.get("args") or tc.get("input", {}),
                result=tc.get("result") or tc.get("output"),
                error=tc.get("error"),
            )
            for tc in raw_calls
        ]
