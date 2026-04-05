from typing import Any

import httpx

from app.agent.tools.base import Tool

_WMO_CODES = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Foggy",
    48: "Icy fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    71: "Slight snow",
    73: "Moderate snow",
    75: "Heavy snow",
    80: "Slight showers",
    81: "Moderate showers",
    82: "Violent showers",
    95: "Thunderstorm",
    96: "Thunderstorm with hail",
    99: "Severe thunderstorm",
}


class WeatherTool(Tool):
    name = "get_weather"
    description = "Get the current weather for a city or location."
    parameters = {
        "type": "object",
        "properties": {
            "location": {
                "type": "string",
                "description": "City name or location, e.g. 'Chennai' or 'New York'.",
            }
        },
        "required": ["location"],
    }

    async def execute(self, params: dict[str, Any]) -> str:
        location = params["location"]
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                # Geocode
                geo = await client.get(
                    "https://geocoding-api.open-meteo.com/v1/search",
                    params={"name": location, "count": 1},
                )
                geo.raise_for_status()
                results = geo.json().get("results", [])
                if not results:
                    return f"Location '{location}' not found."

                lat = results[0]["latitude"]
                lon = results[0]["longitude"]
                name = results[0].get("name", location)
                country = results[0].get("country", "")

                # Fetch weather
                wx = await client.get(
                    "https://api.open-meteo.com/v1/forecast",
                    params={
                        "latitude": lat,
                        "longitude": lon,
                        "current": "temperature_2m,relative_humidity_2m,weathercode,windspeed_10m",
                        "temperature_unit": "celsius",
                        "windspeed_unit": "kmh",
                        "timezone": "auto",
                    },
                )
                wx.raise_for_status()
                current = wx.json()["current"]

            temp = current["temperature_2m"]
            humidity = current["relative_humidity_2m"]
            wind = current["windspeed_10m"]
            code = current["weathercode"]
            condition = _WMO_CODES.get(code, "Unknown")

            return (
                f"{name}, {country}: {condition}, {temp}°C, "
                f"humidity {humidity}%, wind {wind} km/h."
            )
        except Exception as e:
            return f"Weather lookup failed: {e}"
