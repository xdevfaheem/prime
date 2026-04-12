import base64
from typing import Any

import httpx

from app.agent.tools.base import Tool
from app.core.config import settings


class CameraTool(Tool):
    """Captures a frame from the ESP32-CAM on demand."""

    name = "capture_frame"
    description = (
        "Capture a frame from the camera so you can see what the user is looking at "
        "or showing you. Call this when the user says things like 'look at this', "
        "'what do you see', 'can you see this', or asks about something visual."
    )
    parameters = {
        "type": "object",
        "properties": {},
        "required": [],
    }

    async def execute(self, params: dict[str, Any]):
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(settings.ESP32_IP)
                response.raise_for_status()

            image_data = base64.b64encode(response.content).decode("utf-8")

            return [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{image_data}",
                        "detail": "high",
                    },
                },
                {
                    "type": "text",
                    "text": "This is the captured camera frame.",
                },
            ]

        except httpx.TimeoutException:
            return "Error: ESP32-CAM timed out. Check that it's powered and on the network."
        except httpx.HTTPStatusError as e:
            return f"Error: ESP32-CAM returned HTTP {e.response.status_code}."
        except Exception as e:
            return f"Vision error: {e}"
