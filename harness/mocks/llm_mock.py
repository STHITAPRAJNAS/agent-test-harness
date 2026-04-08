"""
Mock LLM backend for fully deterministic, offline agent testing.

Allows tests to run without any real LLM calls by pre-specifying
which response to return for a given prompt pattern.

Useful for:
* CI/CD pipelines without LLM API access
* Testing agent orchestration logic without spending tokens
* Verifying error handling and retry logic

Example::

    backend = MockLLMBackend()
    backend.on_contains("weather in London", respond="It's 15°C and cloudy.")
    backend.on_contains("book a flight", respond_tool_call="search_flights",
                        args={"origin": "LHR", "destination": "JFK"})

    # Attach to ADK agent for testing:
    with backend.patch_adk(agent):
        response = agent.run(session, user_message)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class MockLLMResponse:
    """A canned LLM response."""

    text: str | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    # If set, raise this error instead of returning a response
    error: str | None = None

    @classmethod
    def text_response(cls, text: str) -> "MockLLMResponse":
        return cls(text=text)

    @classmethod
    def tool_call_response(
        cls, tool_name: str, args: dict[str, Any]
    ) -> "MockLLMResponse":
        return cls(tool_calls=[{"name": tool_name, "args": args}])


@dataclass
class _Rule:
    pattern: str
    use_regex: bool
    response: MockLLMResponse


class MockLLMBackend:
    """
    Intercepts LLM calls and returns pre-configured responses.

    Rules are evaluated in registration order; first match wins.
    A default fallback can be set for unmatched prompts.
    """

    def __init__(self, default_response: str = "I don't know.") -> None:
        self._rules: list[_Rule] = []
        self._default = MockLLMResponse(text=default_response)
        self._call_log: list[tuple[str, MockLLMResponse]] = []

    # ------------------------------------------------------------------
    # Rule registration
    # ------------------------------------------------------------------

    def on_contains(
        self,
        substring: str,
        *,
        respond: str | None = None,
        respond_tool_call: str | None = None,
        tool_args: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> "MockLLMBackend":
        """Match prompts containing ``substring`` (case-insensitive)."""
        if respond_tool_call:
            response = MockLLMResponse.tool_call_response(
                respond_tool_call, tool_args or {}
            )
        elif respond:
            response = MockLLMResponse.text_response(respond)
        elif error:
            response = MockLLMResponse(error=error)
        else:
            raise ValueError("One of respond, respond_tool_call, or error must be set.")
        self._rules.append(_Rule(pattern=substring, use_regex=False, response=response))
        return self

    def on_regex(
        self,
        pattern: str,
        *,
        respond: str | None = None,
        respond_tool_call: str | None = None,
        tool_args: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> "MockLLMBackend":
        """Match prompts matching regex ``pattern``."""
        if respond_tool_call:
            response = MockLLMResponse.tool_call_response(
                respond_tool_call, tool_args or {}
            )
        elif respond:
            response = MockLLMResponse.text_response(respond)
        elif error:
            response = MockLLMResponse(error=error)
        else:
            raise ValueError("One of respond, respond_tool_call, or error must be set.")
        self._rules.append(_Rule(pattern=pattern, use_regex=True, response=response))
        return self

    def set_default(self, response: str) -> "MockLLMBackend":
        self._default = MockLLMResponse(text=response)
        return self

    # ------------------------------------------------------------------
    # Resolution
    # ------------------------------------------------------------------

    def resolve(self, prompt: str) -> MockLLMResponse:
        """Find the first matching rule for a prompt."""
        prompt_lower = prompt.lower()
        for rule in self._rules:
            if rule.use_regex:
                if re.search(rule.pattern, prompt, re.IGNORECASE):
                    self._call_log.append((prompt, rule.response))
                    return rule.response
            else:
                if rule.pattern.lower() in prompt_lower:
                    self._call_log.append((prompt, rule.response))
                    return rule.response

        self._call_log.append((prompt, self._default))
        return self._default

    # ------------------------------------------------------------------
    # Inspection helpers
    # ------------------------------------------------------------------

    @property
    def call_count(self) -> int:
        return len(self._call_log)

    def reset(self) -> None:
        self._call_log.clear()
