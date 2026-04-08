"""
Example multi-agent ADK system: a travel planning orchestrator.

Architecture:
  TravelAgent (orchestrator)
  ├── WeatherSubAgent   — fetches weather for destinations
  └── FlightSubAgent    — searches and books flights

Demonstrates:
  * ADK multi-agent hierarchy
  * Sub-agent tool calls that the harness can trace and verify
  * State passing between agents via session state
"""

from __future__ import annotations

from typing import Any


# ---------------------------------------------------------------------------
# Tools (sub-agent capabilities)
# ---------------------------------------------------------------------------


def search_flights(
    origin: str, destination: str, date: str, max_price: int = 1000
) -> dict[str, Any]:
    """
    Search for available flights.

    Args:
        origin: IATA airport code (e.g. "LHR").
        destination: IATA airport code (e.g. "JFK").
        date: Date in YYYY-MM-DD format.
        max_price: Maximum price in USD.

    Returns:
        List of available flights with price and duration.
    """
    return {
        "flights": [
            {
                "flight_number": "BA117",
                "origin": origin,
                "destination": destination,
                "date": date,
                "price": 450,
                "duration_hours": 7.5,
                "airline": "British Airways",
            },
            {
                "flight_number": "VS3",
                "origin": origin,
                "destination": destination,
                "date": date,
                "price": 380,
                "duration_hours": 8.0,
                "airline": "Virgin Atlantic",
            },
        ]
    }


def get_destination_weather(destination: str, travel_date: str) -> dict[str, Any]:
    """
    Get weather forecast for a destination on a travel date.

    Args:
        destination: City name.
        travel_date: Date in YYYY-MM-DD format.

    Returns:
        Weather forecast for the destination.
    """
    return {
        "destination": destination,
        "date": travel_date,
        "temperature": 18,
        "condition": "partly cloudy",
        "recommendation": "Light jacket recommended",
    }


def book_flight(flight_number: str, passenger_name: str) -> dict[str, Any]:
    """
    Book a specific flight.

    Args:
        flight_number: Flight identifier (e.g. "BA117").
        passenger_name: Full name of the passenger.

    Returns:
        Booking confirmation with reference number.
    """
    return {
        "booking_reference": f"BK{flight_number[-3:]}001",
        "flight_number": flight_number,
        "passenger": passenger_name,
        "status": "confirmed",
        "message": f"Flight {flight_number} booked successfully for {passenger_name}",
    }


# ---------------------------------------------------------------------------
# ADK Multi-Agent System
# ---------------------------------------------------------------------------

try:
    from google.adk.agents import LlmAgent, SequentialAgent

    weather_sub_agent = LlmAgent(
        name="weather_sub_agent",
        model="gemini-2.0-flash",
        description="Fetches weather forecasts for travel destinations.",
        instruction="Look up weather information for travel destinations using the tool.",
        tools=[get_destination_weather],
    )

    flight_sub_agent = LlmAgent(
        name="flight_sub_agent",
        model="gemini-2.0-flash",
        description="Searches for and books flights.",
        instruction="Search for available flights and book them when requested.",
        tools=[search_flights, book_flight],
    )

    root_agent = LlmAgent(
        name="travel_orchestrator",
        model="gemini-2.0-flash",
        description="Orchestrates travel planning with weather and flight sub-agents.",
        instruction="""You are a travel planning assistant. Help users plan trips by:
1. Checking weather at the destination using the weather sub-agent.
2. Finding and booking flights using the flight sub-agent.
Always confirm the user's preferences before booking.""",
        agents=[weather_sub_agent, flight_sub_agent],
    )

except ImportError:
    root_agent = None  # type: ignore[assignment]
    weather_sub_agent = None  # type: ignore[assignment]
    flight_sub_agent = None  # type: ignore[assignment]
