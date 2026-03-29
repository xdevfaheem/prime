import asyncio
import base64
import json
from typing import AsyncGenerator

import websockets
from loguru import logger
from websockets.exceptions import WebSocketException

from app.core.config import settings

TTS_MODEL = "lightning-v3.1"
TTS_URL = f"wss://api.smallest.ai/waves/v1/{TTS_MODEL}/get_speech/stream"


# https://waves-docs.smallest.ai/v4.0.0/content/api-references/lightning-v3.1-ws
class TTS:
    def __init__(self, response_q: asyncio.Queue[str | None]):
        self.text_q = response_q
        self.running = True

    async def _send_text(self, ws: websockets.ClientConnection):
        """Reads raw PCM bytes from the queue and forwards them to the WebSocket.
        A None sentinel triggers a finalize signal (flush + end session).
        """
        try:
            while self.running:
                chunk = await self.text_q.get()

                param = {
                    "text": chunk,
                    "voice_id": settings.TTS_VOICE_ID,
                    "sample_rate": settings.OUTPUT_AUDIO_SAMPLE_RATE,
                    "output_format": "pcm",
                    "speed": 1.1,
                }

                if chunk is None:
                    param["flush"] = True
                    logger.info("[TTS]: Sent finalize signal")

                await ws.send(json.dumps(param))  # raw binary frames

        except Exception as e:
            logger.exception(f"[TTS]: Sender error: {e}")
            raise

    async def stream(self) -> AsyncGenerator[bytes]:
        logger.info("[TTS]: Connecting...")
        headers = {"Authorization": "Bearer " + settings.SMALLEST_API_KEY}

        sender_task = None

        try:
            async with websockets.connect(
                TTS_URL,
                additional_headers=headers,
                open_timeout=10,
                ping_interval=10,
                ping_timeout=5,
            ) as ws:
                logger.info("[TTS]: Connected")

                sender_task = asyncio.create_task(self._send_text(ws))
                sender_task.add_done_callback(
                    lambda t: (
                        logger.error(f"[TTS]: Sender crashed: {t.exception()}")
                        if not t.cancelled() and t.exception()
                        else None
                    )
                )

                while self.running:
                    async for raw_msg in ws:
                        data = json.loads(raw_msg)
                        if data.get("status") == "error":
                            error = data.get("error", {})
                            raise Exception(
                                f"[TTS]: WebSocket error: {error.get('message', data)}"
                            )

                        if data.get("status") == "complete":
                            break

                        if data.get("status") == "chunk":
                            audio_b64 = data["data"]["audio"]
                            audio_bytes = base64.b64decode(audio_b64)
                            yield audio_bytes

        except TimeoutError:
            logger.debug("[TTS]: Websocket Timeout")
            raise

        except WebSocketException as e:
            logger.debug(f"[TTS]: Websocket Error: {str(e)}")
            raise

        except Exception as e:
            logger.exception(f"[TTS]: Error: {e}")
            raise

        finally:
            self.running = False

            if sender_task and not sender_task.done():
                sender_task.cancel()
                try:
                    await sender_task
                except asyncio.CancelledError:
                    pass
