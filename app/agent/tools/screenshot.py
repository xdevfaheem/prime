import asyncio
import base64
from io import BytesIO
from typing import Any

from loguru import logger

# Shared with see.py — both write here, orchestrator reads and clears
from app.agent.tools.base import Tool


class ScreenshotTool(Tool):
    name = "take_screenshot"
    description = (
        "Take a screenshot of the user's screen so you can see what they're working on. "
        "Call this when the user asks you to look at their screen, debug a UI issue, "
        "or describe what's currently on their display."
    )
    parameters = {"type": "object", "properties": {}, "required": []}

    async def execute(self, params: dict[str, Any]):

        def take_screenshot():
            try:
                import PIL.ImageGrab  # type: ignore

                img = PIL.ImageGrab.grab()
                # Resize to reduce token cost — max 1280px wide
                max_w = 1280
                if img.width > max_w:
                    ratio = max_w / img.width
                    img = img.resize((max_w, int(img.height * ratio)))

                buf = BytesIO()
                img.save(buf, format="JPEG", quality=75)
                image_array = [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode('utf-8')}",
                            "detail": "medium",
                        },
                    },
                    {
                        "type": "text",
                        "text": "This is the captured camera frame.",
                    },
                ]
                return image_array

            except Exception as e:
                logger.exception(str(e))
                return f"Screenshot failed: {e}"

        return await asyncio.to_thread(take_screenshot)
