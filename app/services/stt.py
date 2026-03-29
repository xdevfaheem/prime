import asyncio
import json
from dataclasses import dataclass
from typing import AsyncGenerator
from urllib.parse import urlencode

import websockets
from loguru import logger

from app.core.config import settings
from app.utils import cancel_task

STT_WS_URL = "wss://api.smallest.ai/waves/v1/pulse/get_text"


@dataclass
class STTMessage:
    transcript: str
    is_final: bool  # True = high-accuracy utterance segment, False = interim


class STT:
    def __init__(self, in_q: asyncio.Queue[bytes | None]):
        self.audio_in_q = in_q
        self.running = True

    async def _send_audio(self, ws: websockets.ClientConnection):
        while self.running:
            chunk = await self.audio_in_q.get()
            if chunk is None:
                await ws.send(json.dumps({"type": "finalize"}))
                logger.info("[STT]: Sent finalize signal")
                continue
            await ws.send(chunk)

    async def stream(self) -> AsyncGenerator[STTMessage]:
        logger.info("[STT]: Connecting...")
        params = {
            "language": settings.SOURCE_LANG,
            "encoding": "linear16",
            "sample_rate": settings.INPUT_AUDIO_SAMPLE_RATE,
        }
        headers = {"Authorization": "Bearer " + settings.SMALLEST_API_KEY}
        sender_task = None

        try:
            async with websockets.connect(
                f"{STT_WS_URL}?{urlencode(params)}",
                additional_headers=headers,
                open_timeout=10,
            ) as ws:
                logger.info("[STT]: Connected")
                sender_task = asyncio.create_task(self._send_audio(ws))

                async for raw_msg in ws:
                    msg = json.loads(raw_msg)
                    transcript = msg.get("transcript", "").strip()
                    is_final = msg.get("is_final", False)

                    if transcript:
                        logger.debug(
                            f"[STT]: {'[FINAL]' if is_final else '[partial]'} {transcript!r}"
                        )
                        yield STTMessage(transcript=transcript, is_final=is_final)

                    if msg.get("is_last"):
                        logger.info("[STT]: Session complete")
                        break

        finally:
            self.running = False
            await cancel_task(sender_task)
