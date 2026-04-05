import asyncio
import base64
from typing import Any

from app.agent.tools.base import Tool


class CameraTool(Tool):
    """captures a frame from the webcam on demand."""
    name = "capture_frame"
    description = (
        "Capture a frame from the webcam so you can see what the user is looking at "
        "or showing you. Call this when the user says things like 'look at this', "
        "'what do you see', 'can you see this', or asks about something visual."
    )
    parameters = {
        "type": "object",
        "properties": {},
        "required": [],
    }

    async def execute(self, params: dict[str, Any]):

        def capture_frame():
            try:
                import cv2

                cap = cv2.VideoCapture(0)
                if not cap.isOpened():
                    return "Camera not available."

                ret, frame = cap.read()
                cap.release()

                if not ret:
                    return "Failed to capture frame."

                _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                image_array = [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{base64.b64encode(buf).decode('utf-8')}",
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
                return f"Vision error: {e}"

        return await asyncio.to_thread(capture_frame)
