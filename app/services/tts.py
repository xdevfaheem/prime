import asyncio
import base64
import contextlib
import json
import uuid
from collections.abc import AsyncGenerator

import websockets
from loguru import logger

from app.core.config import settings

# https://docs.gnani.ai/api/TTS/tts-websocket
TTS_WS_URL = "wss://api.vachana.ai/api/v1/tts"
TTS_MODEL = "timbre-v3.0"


def _strip_wav(data: bytes) -> bytes:
    return data[44:] if len(data) > 44 and data[:4] == b"RIFF" else data


class TTS:
    """Persistent WebSocket client for Gnani timbre-v3.0 streaming TTS."""

    def __init__(
        self,
        q: asyncio.Queue[str | None],
        barge_in: asyncio.Event | None = None,
    ):
        self.q = q
        self.barge_in = barge_in
        self._ws: websockets.ClientConnection | None = None
        self._warm_task: asyncio.Task | None = None
        self._audio_config = {
            "sample_rate": settings.PIPELINE_OUTPUT_SAMPLE_RATE,
            "encoding": "linear_pcm",
            "num_channels": 1,
            "sample_width": 2,
            "container": "raw",
        }

    async def _ensure_ws(self) -> websockets.ClientConnection:
        if self._ws is None or self._ws.state is not websockets.State.OPEN:
            headers = {
                "Content-Type": "application/json",
                "X-API-Key-ID": settings.GNANI_API_KEY,
                "X-API-Request-ID": f"req_{uuid.uuid4().hex[:12]}",
                "x-idle-timeout-sec": "300",
            }
            self._ws = await websockets.connect(
                TTS_WS_URL,
                additional_headers=headers,
                open_timeout=15,
                ping_interval=20,
                ping_timeout=20,
            )
            logger.info("[TTS]: Persistent WS connected")
        return self._ws

    async def _close_ws(self):
        if self._ws is not None:
            ws, self._ws = self._ws, None
            with contextlib.suppress(Exception):
                await ws.close()

    def _schedule_warm(self):
        if self._warm_task is None or self._warm_task.done():
            self._warm_task = asyncio.create_task(self._warm())

    async def _warm(self):
        with contextlib.suppress(Exception):
            await self._ensure_ws()

    async def _synthesize(self, text: str) -> AsyncGenerator[bytes, None]:
        body = json.dumps(
            {
                "text": text,
                "model": TTS_MODEL,
                "voice": settings.TTS_VOICE_ID,
                "language": settings.TARGET_LANG,
                "audio_config": self._audio_config,
                "request_id": f"req_{uuid.uuid4().hex[:12]}",
            }
        )

        # Retry once if the persistent WS went stale between turns.
        for attempt in range(2):
            try:
                ws = await self._ensure_ws()
                await ws.send(body)
                seen_start = False

                async for raw in ws:
                    if self.barge_in and self.barge_in.is_set():
                        await self._close_ws()
                        self._schedule_warm()
                        return

                    if isinstance(raw, bytes):
                        yield _strip_wav(raw)
                        continue

                    try:
                        payload = json.loads(raw)
                    except (json.JSONDecodeError, TypeError):
                        continue

                    msg_type = payload.get("type")
                    if msg_type == "start":
                        seen_start = True
                    elif msg_type == "audio":
                        if audio_b64 := (payload.get("data") or {}).get("audio"):
                            yield _strip_wav(base64.b64decode(audio_b64))
                    elif msg_type == "complete":
                        # Gnani sends two complete frames: data(is_final=True) then
                        # message="Streaming completed" (with request_id). Only return on the latter.
                        if audio_b64 := (payload.get("data") or {}).get("audio"):
                            yield _strip_wav(base64.b64decode(audio_b64))
                        if "request_id" in payload and seen_start:
                            return
                    elif msg_type == "error":
                        logger.error(f"[TTS]: Server error: {payload.get('message', payload)}")
                        return
                # Server closed cleanly after finishing the utterance.
                await self._close_ws()
                return
            except websockets.ConnectionClosed:
                await self._close_ws()
                if attempt == 1:
                    raise

    async def stream(self) -> AsyncGenerator[bytes | None, None]:
        # Pre-warm so the greeting and first turn skip TLS/WS handshake.
        try:
            await self._ensure_ws()
        except Exception as e:
            logger.warning(f"[TTS]: Pre-warm failed (will retry on demand): {e}")

        try:
            while True:
                chunk = await self.q.get()
                if chunk is None:
                    yield None
                    continue

                if self.barge_in and self.barge_in.is_set():
                    continue

                try:
                    async for audio in self._synthesize(chunk):
                        yield audio
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    logger.error(f"[TTS]: Synthesis error: {e}")
        finally:
            if self._warm_task and not self._warm_task.done():
                self._warm_task.cancel()
            await self._close_ws()
