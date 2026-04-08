"""
Mock tool registry for deterministic agent testing.

Allows replacing real external tools (APIs, databases, services) with
controlled fakes that return predictable, verifiable responses.

Example::

    registry = MockToolRegistry()

    @registry.mock("get_weather")
    async def mock_weather(city: str) -> dict:
        return {"temperature": 22, "condition": "sunny", "city": city}

    # Or use call-specific overrides:
    registry.add("search_web", returns={"results": ["result1", "result2"]})
    registry.add("search_web", args={"query": "python"}, returns={"results": []})
"""

from __future__ import annotations

import asyncio
import functools
import inspect
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Awaitable

logger = logging.getLogger(__name__)


@dataclass
class MockCall:
    """Records one invocation of a mock tool."""

    name: str
    args: dict[str, Any]
    result: Any
    error: str | None = None


@dataclass
class MockTool:
    """
    A mock for a single tool function.

    Supports:
    * Static return value (``returns=``)
    * Dynamic handler (``handler=``)
    * Arg-specific overrides (checked before the default)
    * Call recording for assertion in tests
    """

    name: str
    default_returns: Any = None
    default_error: str | None = None
    handler: Callable[..., Any] | None = None

    # List of (arg_filter, return_value, error) — checked in order
    _overrides: list[tuple[dict[str, Any], Any, str | None]] = field(
        default_factory=list, repr=False
    )
    _calls: list[MockCall] = field(default_factory=list, repr=False)

    def on(
        self,
        args: dict[str, Any],
        returns: Any = None,
        raises: str | None = None,
    ) -> "MockTool":
        """Add an arg-specific override (checked before default)."""
        self._overrides.append((args, returns, raises))
        return self

    async def call(self, **kwargs: Any) -> Any:
        """Invoke the mock and record the call."""
        # Check arg-specific overrides first
        for arg_filter, ret, err in self._overrides:
            if all(kwargs.get(k) == v for k, v in arg_filter.items()):
                call = MockCall(name=self.name, args=kwargs, result=ret, error=err)
                self._calls.append(call)
                if err:
                    raise RuntimeError(err)
                return ret

        # Use dynamic handler
        if self.handler is not None:
            if inspect.iscoroutinefunction(self.handler):
                result = await self.handler(**kwargs)
            else:
                result = self.handler(**kwargs)
            self._calls.append(MockCall(name=self.name, args=kwargs, result=result))
            return result

        # Use static default
        if self.default_error:
            self._calls.append(
                MockCall(name=self.name, args=kwargs, result=None, error=self.default_error)
            )
            raise RuntimeError(self.default_error)

        self._calls.append(MockCall(name=self.name, args=kwargs, result=self.default_returns))
        return self.default_returns

    @property
    def calls(self) -> list[MockCall]:
        return list(self._calls)

    @property
    def call_count(self) -> int:
        return len(self._calls)

    def assert_called(self) -> None:
        assert self._calls, f"Expected tool '{self.name}' to be called, but it was not."

    def assert_called_with(self, **kwargs: Any) -> None:
        for call in self._calls:
            if all(call.args.get(k) == v for k, v in kwargs.items()):
                return
        raise AssertionError(
            f"Tool '{self.name}' was not called with args {kwargs}. "
            f"Actual calls: {[c.args for c in self._calls]}"
        )

    def assert_not_called(self) -> None:
        assert not self._calls, (
            f"Expected tool '{self.name}' NOT to be called, "
            f"but it was called {self.call_count} time(s)."
        )

    def reset(self) -> None:
        self._calls.clear()


class MockToolRegistry:
    """
    Registry of mock tools.

    Integrates with Google ADK by patching tool functions before the
    agent runs, then restoring them afterwards.

    Usage in tests::

        registry = MockToolRegistry()
        registry.add("get_weather", returns={"temp": 20, "unit": "C"})

        async with registry.patch(agent):
            response = await runner.run(dataset)

        registry["get_weather"].assert_called_with(city="London")
    """

    def __init__(self) -> None:
        self._mocks: dict[str, MockTool] = {}

    def add(
        self,
        name: str,
        *,
        returns: Any = None,
        raises: str | None = None,
        handler: Callable[..., Any] | None = None,
    ) -> MockTool:
        """Register a mock for a tool by name."""
        mock = MockTool(
            name=name,
            default_returns=returns,
            default_error=raises,
            handler=handler,
        )
        self._mocks[name] = mock
        return mock

    def mock(self, name: str) -> Callable[[Callable], MockTool]:
        """Decorator to register a function as a tool mock handler."""
        def decorator(fn: Callable) -> MockTool:
            return self.add(name, handler=fn)
        return decorator

    def __getitem__(self, name: str) -> MockTool:
        return self._mocks[name]

    def __contains__(self, name: str) -> bool:
        return name in self._mocks

    def get_callable(self, name: str) -> Callable[..., Awaitable[Any]] | None:
        """Return an async callable for the named mock (for ADK tool patching)."""
        if name not in self._mocks:
            return None
        mock = self._mocks[name]

        async def _callable(**kwargs: Any) -> Any:
            return await mock.call(**kwargs)

        functools.update_wrapper(_callable, mock.call)
        _callable.__name__ = name  # type: ignore[attr-defined]
        return _callable

    def reset_all(self) -> None:
        for mock in self._mocks.values():
            mock.reset()

    def all_calls(self) -> dict[str, list[MockCall]]:
        return {name: mock.calls for name, mock in self._mocks.items()}

    def summary(self) -> str:
        lines = ["Mock Tool Call Summary:"]
        for name, mock in self._mocks.items():
            lines.append(f"  {name}: {mock.call_count} call(s)")
            for call in mock.calls:
                lines.append(f"    args={call.args} → result={call.result}")
        return "\n".join(lines)


def tool_mock(
    name: str,
    returns: Any = None,
    raises: str | None = None,
) -> MockTool:
    """Shorthand factory for a single MockTool (useful in pytest fixtures)."""
    return MockTool(name=name, default_returns=returns, default_error=raises)
