import asyncio
import base64
import json
from typing import AsyncGenerator

import websockets
from loguru import logger

from app.core.config import settings
from app.core.utils import cancel_task

TTS_URL = "wss://api.smallest.ai/waves/v1/tts/live"


# https://waves-docs.smallest.ai/v4.0.0/content/api-references/lightning-v3.1-ws
# https://docs.smallest.ai/waves/documentation/text-to-speech-lightning/
class TTS:
    def __init__(self, q: asyncio.Queue[str | None]):
        self.q = q
        self.running = True

    async def _send_text(self, ws: websockets.ClientConnection):
        while self.running:
            chunk = await self.q.get()
            await ws.send(
                json.dumps(
                    {
                        "text": chunk,
                        "voice_id": settings.TTS_VOICE_ID,
                        "sample_rate": settings.PIPELINE_OUTPUT_SAMPLE_RATE,
                        "model": "lightning_v3.1",
                        "output_format": "pcm",
                        "language": "auto",
                        "speed": 1.1,
                        "complete_backoff_ms": 3000,
                        **({"flush": True} if chunk is None else {}),
                    }
                )
            )
            if chunk is None:
                logger.info("[TTS]: Sent finalize signal")

    async def stream(self) -> AsyncGenerator[bytes | None]:
        logger.info("[TTS]: Connecting...")
        headers = {"Authorization": "Bearer " + settings.SMALLEST_API_KEY}
        sender_task = None

        try:
            async with websockets.connect(
                TTS_URL, additional_headers=headers, ping_timeout=10, ping_interval=20
            ) as ws:
                logger.info("[TTS]: Connected")
                sender_task = asyncio.create_task(self._send_text(ws))

                async for raw_msg in ws:
                    data = json.loads(raw_msg)
                    status = data.get("status")

                    if status == "error":
                        raise Exception(
                            f"[TTS]: {data.get('error', {}).get('message', data)}"
                        )

                    if status == "complete":
                        yield None

                    if status == "chunk":
                        yield base64.b64decode(data["data"]["audio"])

        finally:
            self.running = False
            await cancel_task(sender_task)
