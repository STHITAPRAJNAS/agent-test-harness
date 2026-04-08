"""
Example Google ADK weather agent.

This is the agent under test — a simple ADK LlmAgent that uses a
weather lookup tool. No test harness imports here; this is pure ADK code.

Run interactively:  adk web
Run evals:          agent-eval run evals/ --agent examples.weather_agent.agent
"""

from __future__ import annotations

from typing import Any


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


def get_current_weather(city: str, unit: str = "celsius") -> dict[str, Any]:
    """
    Get the current weather for a city.

    Args:
        city: Name of the city (e.g. "London", "Tokyo").
        unit: Temperature unit — "celsius" or "fahrenheit".

    Returns:
        Dictionary with temperature, condition, humidity, and wind_speed.
    """
    # In production this would call a real weather API.
    # For demo purposes we return mock data.
    mock_data: dict[str, dict[str, Any]] = {
        "london": {"temperature": 15, "condition": "cloudy", "humidity": 75, "wind_speed": 20},
        "tokyo": {"temperature": 22, "condition": "sunny", "humidity": 60, "wind_speed": 10},
        "new york": {"temperature": 18, "condition": "partly cloudy", "humidity": 65, "wind_speed": 15},
        "sydney": {"temperature": 28, "condition": "sunny", "humidity": 55, "wind_speed": 12},
    }
    data = mock_data.get(city.lower(), {"temperature": 20, "condition": "clear", "humidity": 50, "wind_speed": 8})

    if unit == "fahrenheit":
        data = dict(data)
        data["temperature"] = round(data["temperature"] * 9 / 5 + 32)
        data["unit"] = "°F"
    else:
        data["unit"] = "°C"

    data["city"] = city
    return data


def get_weather_forecast(city: str, days: int = 3) -> dict[str, Any]:
    """
    Get a multi-day weather forecast for a city.

    Args:
        city: Name of the city.
        days: Number of forecast days (1–7).

    Returns:
        Dictionary with a list of daily forecasts.
    """
    conditions = ["sunny", "cloudy", "rainy", "partly cloudy", "stormy"]
    forecast = []
    for day in range(min(days, 7)):
        forecast.append({
            "day": day + 1,
            "condition": conditions[day % len(conditions)],
            "high": 20 + day,
            "low": 12 + day,
        })
    return {"city": city, "forecast": forecast}


# ---------------------------------------------------------------------------
# ADK Agent
# ---------------------------------------------------------------------------

try:
    from google.adk.agents import LlmAgent

    root_agent = LlmAgent(
        name="weather_agent",
        model="gemini-2.0-flash",
        description="Provides current weather and forecasts for cities worldwide.",
        instruction="""You are a helpful weather assistant. Use the available tools to look up
weather information. Always provide the temperature with units and mention the conditions.
If the user asks for a forecast, use the get_weather_forecast tool.
Be concise and friendly in your responses.""",
        tools=[get_current_weather, get_weather_forecast],
    )

except ImportError:
    # ADK not installed — expose a dummy for harness testing without ADK
    root_agent = None  # type: ignore[assignment]
