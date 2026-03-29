import asyncio
import json
from dataclasses import dataclass
from typing import AsyncGenerator
from urllib.parse import urlencode

import websockets
from loguru import logger
from websockets.exceptions import WebSocketException

from app.core.config import settings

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
        """Reads raw PCM bytes from the queue and forwards them to the WebSocket.
        A None sentinel triggers a finalize signal (flush + end session).
        """
        try:
            while self.running:
                chunk = await self.audio_in_q.get()

                if chunk is None:
                    await ws.send(json.dumps({"type": "finalize"}))
                    logger.info("[STT]: Sent finalize signal")
                    continue

                await ws.send(chunk)  # raw binary frames

        except Exception as e:
            logger.exception(f"[STT]: Sender error: {e}")
            raise

    async def stream(self) -> AsyncGenerator[STTMessage]:
        logger.info("[STT]: Connecting...")
        params = {
            "language": settings.SOURCE_LANG,
            "encoding": "linear16",
            "sample_rate": settings.INPUT_AUDIO_SAMPLE_RATE,
        }

        WS_URL = f"{STT_WS_URL}?{urlencode(params)}"
        headers = {"Authorization": "Bearer " + settings.SMALLEST_API_KEY}

        sender_task = None

        try:
            async with websockets.connect(
                WS_URL,
                additional_headers=headers,
                open_timeout=10,
            ) as ws:
                logger.info("[STT]: Connected")

                sender_task = asyncio.create_task(self._send_audio(ws))
                sender_task.add_done_callback(
                    lambda t: (
                        logger.error(f"[STT]: Sender crashed: {t.exception()}")
                        if not t.cancelled() and t.exception()
                        else None
                    )
                )
                while self.running:
                    async for raw_msg in ws:
                        msg = json.loads(raw_msg)
                        transcript = msg.get("transcript", "").strip()
                        is_final = msg.get("is_final", False)
                        is_last = msg.get("is_last", False)

                        if transcript:
                            logger.debug(
                                f"[STT]: {'[FINAL]' if is_final else '[partial]'} {transcript!r}"
                            )
                            yield STTMessage(transcript=transcript, is_final=is_final)

                        if is_last:
                            logger.info("[STT]: Session complete")
                            break

        except TimeoutError:
            logger.debug("[STT]: Websocket Timeout")
            raise

        except WebSocketException as e:
            logger.debug(f"[STT]: Websocket Error: {str(e)}")
            raise

        except Exception as e:
            logger.exception(f"[STT]: Error: {e}")
            raise

        finally:
            self.running = False

            if sender_task and not sender_task.done():
                sender_task.cancel()
                try:
                    await sender_task
                except asyncio.CancelledError:
                    pass
