"""
In-process mock A2A server for deterministic testing.

Starts a lightweight ASGI/httpx server that implements the A2A protocol.
Tests can register canned responses per (session, message pattern) and
the server will return them — no real agent or network needed.

Usage in tests::

    from harness.mocks.a2a_server import MockA2AServer

    async with MockA2AServer() as server:
        # Register responses
        server.on_contains("weather in London",
                           respond="It's 15°C and cloudy.",
                           tool_calls=[{"name": "get_weather", "args": {"city": "London"}}])

        # Point the adapter at the mock
        adapter = A2AAdapter(base_url=server.base_url)
        response = await adapter.run(eval_case)

        # Inspect calls
        assert server.call_count == 1
"""

from __future__ import annotations

import asyncio
import json
import re
import uuid
from dataclasses import dataclass, field
from typing import Any

# We implement using raw asyncio HTTP — no framework dependency
import http.server
import threading
from io import BytesIO


@dataclass
class _Rule:
    pattern: str
    use_regex: bool
    response_text: str
    tool_calls: list[dict[str, Any]]
    state: str = "completed"
    streaming: bool = False


@dataclass
class _Call:
    task_id: str
    session_id: str | None
    message_text: str
    response_text: str


class MockA2AServer:
    """
    Minimal mock A2A server that runs in a background thread.

    Implements:
    - GET  /.well-known/agent.json
    - POST /tasks/send
    - POST /tasks/sendSubscribe  (SSE streaming)
    - GET  /tasks/{id}
    - POST /tasks/{id}/cancel
    """

    def __init__(
        self,
        name: str = "mock-a2a-agent",
        description: str = "Mock A2A agent for testing",
        supports_streaming: bool = True,
        host: str = "127.0.0.1",
        port: int = 0,  # 0 = auto-assign
    ) -> None:
        self.name = name
        self.description = description
        self.supports_streaming = supports_streaming
        self.host = host
        self._port = port
        self._rules: list[_Rule] = []
        self._tasks: dict[str, dict[str, Any]] = {}
        self._calls: list[_Call] = []
        self._server: _ThreadedHTTPServer | None = None
        self._default_response = "I don't know."

    # ------------------------------------------------------------------
    # Rule registration
    # ------------------------------------------------------------------

    def on_contains(
        self,
        substring: str,
        *,
        respond: str,
        tool_calls: list[dict[str, Any]] | None = None,
        streaming: bool = False,
    ) -> "MockA2AServer":
        self._rules.append(
            _Rule(
                pattern=substring,
                use_regex=False,
                response_text=respond,
                tool_calls=tool_calls or [],
                streaming=streaming,
            )
        )
        return self

    def on_regex(
        self,
        pattern: str,
        *,
        respond: str,
        tool_calls: list[dict[str, Any]] | None = None,
        streaming: bool = False,
    ) -> "MockA2AServer":
        self._rules.append(
            _Rule(
                pattern=pattern,
                use_regex=True,
                response_text=respond,
                tool_calls=tool_calls or [],
                streaming=streaming,
            )
        )
        return self

    def set_default(self, response: str) -> "MockA2AServer":
        self._default_response = response
        return self

    # ------------------------------------------------------------------
    # Context manager lifecycle
    # ------------------------------------------------------------------

    async def __aenter__(self) -> "MockA2AServer":
        self.start()
        return self

    async def __aexit__(self, *_: Any) -> None:
        self.stop()

    def start(self) -> None:
        self._server = _ThreadedHTTPServer(self)
        self._server.start()
        self._port = self._server.port

    def stop(self) -> None:
        if self._server:
            self._server.stop()

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self._port}"

    # ------------------------------------------------------------------
    # Inspection helpers
    # ------------------------------------------------------------------

    @property
    def call_count(self) -> int:
        return len(self._calls)

    @property
    def calls(self) -> list[_Call]:
        return list(self._calls)

    def reset(self) -> None:
        self._calls.clear()
        self._tasks.clear()

    # ------------------------------------------------------------------
    # Internal: resolve a message to a response
    # ------------------------------------------------------------------

    def _resolve(self, message_text: str) -> _Rule:
        lower = message_text.lower()
        for rule in self._rules:
            if rule.use_regex:
                if re.search(rule.pattern, message_text, re.IGNORECASE):
                    return rule
            else:
                if rule.pattern.lower() in lower:
                    return rule
        return _Rule(
            pattern="*",
            use_regex=False,
            response_text=self._default_response,
            tool_calls=[],
        )

    def _handle_send_task(self, body: dict[str, Any]) -> dict[str, Any]:
        task_id = body.get("id") or str(uuid.uuid4())
        session_id = body.get("sessionId")
        message = body.get("message", {})
        parts = message.get("parts", [])
        message_text = " ".join(
            p.get("text", "") for p in parts if p.get("type") == "text"
        ).strip()

        rule = self._resolve(message_text)
        self._calls.append(
            _Call(
                task_id=task_id,
                session_id=session_id,
                message_text=message_text,
                response_text=rule.response_text,
            )
        )

        artifacts: list[dict[str, Any]] = [
            {"parts": [{"type": "text", "text": rule.response_text}], "index": 0}
        ]
        if rule.tool_calls:
            artifacts.append(
                {
                    "name": "tool_calls",
                    "parts": [{"type": "data", "data": rule.tool_calls}],
                    "index": 1,
                }
            )

        task = {
            "id": task_id,
            "sessionId": session_id,
            "status": {
                "state": rule.state,
                "message": {
                    "role": "agent",
                    "parts": [{"type": "text", "text": rule.response_text}],
                },
            },
            "artifacts": artifacts,
            "metadata": {"tool_calls": rule.tool_calls},
        }
        self._tasks[task_id] = task
        return task

    def _handle_send_subscribe(self, body: dict[str, Any]) -> str:
        """Build SSE response string for streaming endpoint."""
        task = self._handle_send_task(body)
        task_id = task["id"]
        lines: list[str] = []

        # Emit working status
        lines.append(
            "data: "
            + json.dumps({
                "type": "TaskStatusUpdateEvent",
                "taskId": task_id,
                "status": {"state": "working"},
                "final": False,
            })
        )
        lines.append("")

        # Emit artifact chunks
        for artifact in task.get("artifacts", []):
            lines.append(
                "data: "
                + json.dumps({
                    "type": "TaskArtifactUpdateEvent",
                    "taskId": task_id,
                    "artifact": artifact,
                })
            )
            lines.append("")

        # Emit completed status
        lines.append(
            "data: "
            + json.dumps({
                "type": "TaskStatusUpdateEvent",
                "taskId": task_id,
                "status": task["status"],
                "final": True,
            })
        )
        lines.append("")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Minimal threaded HTTP server (no framework dep)
# ---------------------------------------------------------------------------


class _ThreadedHTTPServer:
    def __init__(self, mock: MockA2AServer) -> None:
        self.mock = mock
        self._httpd: http.server.HTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port: int = 0

    def start(self) -> None:
        import socketserver

        mock = self.mock

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass  # suppress access log noise

            def do_GET(self) -> None:
                if self.path == "/.well-known/agent.json":
                    self._send_json(self._agent_card())
                elif self.path.startswith("/tasks/") and not self.path.endswith("/cancel"):
                    task_id = self.path.split("/")[-1]
                    task = mock._tasks.get(task_id)
                    if task:
                        self._send_json(task)
                    else:
                        self.send_error(404)
                else:
                    self.send_error(404)

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", 0))
                body_bytes = self.rfile.read(length)
                body = json.loads(body_bytes) if body_bytes else {}

                if self.path == "/tasks/send":
                    task = mock._handle_send_task(body)
                    self._send_json(task)

                elif self.path == "/tasks/sendSubscribe":
                    sse_body = mock._handle_send_subscribe(body)
                    content = sse_body.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Content-Length", str(len(content)))
                    self.end_headers()
                    self.wfile.write(content)

                elif self.path.endswith("/cancel"):
                    task_id = self.path.split("/")[-2]
                    task = mock._tasks.get(task_id, {"id": task_id})
                    task["status"] = {"state": "canceled"}
                    self._send_json(task)

                else:
                    self.send_error(404)

            def _send_json(self, data: dict[str, Any]) -> None:
                body = json.dumps(data).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _agent_card(self) -> dict[str, Any]:
                return {
                    "name": mock.name,
                    "description": mock.description,
                    "url": mock.base_url,
                    "version": "1.0",
                    "capabilities": {
                        "streaming": mock.supports_streaming,
                        "pushNotifications": False,
                    },
                    "defaultInputModes": ["text"],
                    "defaultOutputModes": ["text"],
                    "skills": [],
                }

        self._httpd = socketserver.TCPServer((mock.host, mock._port), Handler)
        self._httpd.allow_reuse_address = True
        self.port = self._httpd.server_address[1]
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._httpd:
            self._httpd.shutdown()
