import asyncio
import base64
import json
from typing import AsyncGenerator

import websockets
from loguru import logger

from app.core.config import settings
from app.utils import cancel_task

# https://waves-docs.smallest.ai/v4.0.0/content/api-references/websocket#timeout-behavior
TIMEOUT = 60
TTS_MODEL = "lightning-v3.1"
TTS_URL = (
    f"wss://api.smallest.ai/waves/v1/{TTS_MODEL}/get_speech/stream?timeout={TIMEOUT}"
)


# https://waves-docs.smallest.ai/v4.0.0/content/api-references/lightning-v3.1-ws
class TTS:
    def __init__(self, response_q: asyncio.Queue[str | None]):
        self.text_q = response_q
        self.running = True
        self.interrupt = False

    async def _send_text(self, ws: websockets.ClientConnection):
        while self.running:
            chunk = await self.text_q.get()
            await ws.send(
                json.dumps(
                    {
                        "text": chunk,
                        "voice_id": settings.TTS_VOICE_ID,
                        "sample_rate": settings.OUTPUT_AUDIO_SAMPLE_RATE,
                        "output_format": "pcm",
                        "speed": 1.2,
                        "complete_backoff_ms": 2000,
                        **({"flush": True} if chunk is None else {}),
                    }
                )
            )
            if chunk is None:
                logger.info("[TTS]: Sent finalize signal")

    async def stream(self) -> AsyncGenerator[bytes]:
        logger.info("[TTS]: Connecting...")
        headers = {"Authorization": "Bearer " + settings.SMALLEST_API_KEY}
        sender_task = None

        try:
            async with websockets.connect(
                TTS_URL,
                additional_headers=headers,
                open_timeout=10,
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
                        # triggers end-of-reponse (state-switching responding -> listening)
                        self.interrupt = False
                        yield None

                    if status == "chunk" and not self.interrupt:
                        yield base64.b64decode(data["data"]["audio"])

        finally:
            self.running = False
            await cancel_task(sender_task)
