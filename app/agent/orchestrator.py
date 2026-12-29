import asyncio
import time
import uuid
from collections.abc import AsyncGenerator
from typing import Any

from loguru import logger
from openai import AsyncOpenAI

from app.agent.context import AgentContext
from app.agent.tools.registry import ToolRegistry
from app.core.config import settings
from app.core.utils import pop_stream_chunk


class Agent:
    def __init__(self, transcript_q: asyncio.Queue, barge_in: asyncio.Event):
        self.transcript_q = transcript_q
        self.barge_in = barge_in
        self.session_id = f"prime_session_{uuid.uuid1()}"
        # openai + openai-compatible providers client
        self.client = AsyncOpenAI(
            api_key=settings.LLM_API_KEY,
            base_url=settings.LLM_API_BASE,
            max_retries=1,
            timeout=15,
        )

        # load whole context (sys prompt (identity, agent files, agent skills) + history), memory will be loaded lazily
        self.context = AgentContext()
        self.tools = ToolRegistry()
        self.last_ttft_ms: float | None = None

    async def close(self):
        await self.client.close()

    async def _stream_completion(
        self,
    ) -> AsyncGenerator[tuple[str, Any], None]:
        """Stream OpenAI completion, yielding ('text', chunk) as clauses finish and ('done', (msg, reason)) at end."""
        effort = (settings.LLM_REASONING_EFFORT or "none").lower()
        reasoning = (
            {"enabled": False}
            if effort == "none"
            else {"enabled": True, "effort": effort, "summary": "auto"}
        )

        t0 = time.monotonic()
        stream = await self.client.chat.completions.create(
            model=settings.LLM_ID,
            messages=self.context.get_messages(),
            tools=self.tools.get_definitions(),
            tool_choice="auto",
            max_completion_tokens=4096,
            stream=True,
            extra_body={
                "reasoning": reasoning,
                "provider": {"sort": "latency", "allow_fallbacks": True},
                "session_id": self.session_id,
            },
        )

        content_parts: list[str] = []
        reasoning_details: dict[int, dict[str, Any]] = {}
        tool_calls: dict[int, dict[str, Any]] = {}
        finish_reason: str | None = None
        tts_buf = ""
        first_chunk = True
        self.last_ttft_ms = None

        try:
            async for event in stream:
                if self.barge_in.is_set():
                    break
                if not event.choices:
                    continue

                choice = event.choices[0]
                if choice.finish_reason:
                    finish_reason = choice.finish_reason

                delta = choice.delta
                if delta.content:
                    if self.last_ttft_ms is None:
                        self.last_ttft_ms = (time.monotonic() - t0) * 1000
                    content_parts.append(delta.content)
                    tts_buf += delta.content
                    chunk, tts_buf = pop_stream_chunk(
                        tts_buf, min_hard=4 if first_chunk else 20
                    )
                    if chunk:
                        first_chunk = False
                        yield "text", chunk

                if rd := getattr(delta, "reasoning_details", None):
                    for item in rd:
                        if not isinstance(item, dict):
                            continue
                        idx = item.get("index", 0)
                        prev = reasoning_details.get(idx)
                        if prev and "text" in item and "text" in prev:
                            prev["text"] += item["text"]
                        else:
                            reasoning_details[idx] = dict(item)

                if delta.tool_calls:
                    for tc in delta.tool_calls:
                        entry = tool_calls.setdefault(
                            tc.index,
                            {
                                "id": "",
                                "type": "function",
                                "function": {"name": "", "arguments": ""},
                            },
                        )
                        if tc.id:
                            entry["id"] = tc.id
                        if tc.function:
                            if tc.function.name:
                                entry["function"]["name"] += tc.function.name
                            if tc.function.arguments:
                                entry["function"]["arguments"] += tc.function.arguments
        finally:
            await stream.close()

        if not self.barge_in.is_set():
            tail, _ = pop_stream_chunk(tts_buf, final=True)
            if tail:
                yield "text", tail

        message: dict[str, Any] = {"role": "assistant"}
        if content_parts:
            message["content"] = "".join(content_parts)
        if tool_calls:
            message["tool_calls"] = [tool_calls[i] for i in sorted(tool_calls)]
        if reasoning_details:
            message["reasoning_details"] = [
                reasoning_details[i] for i in sorted(reasoning_details)
            ]

        yield "done", (message, finish_reason)

    async def stream(self) -> AsyncGenerator[str | None, None]:
        while True:
            user_query = await self.transcript_q.get()
            self.context.add_user_message(user_query)

            # Think → (tool call → observe)* → speak
            while True:
                if self.barge_in.is_set():
                    self.context.interrupt()
                    logger.info("[LLM]: Barge-in before LLM call — aborting turn.")
                    break

                message: dict[str, Any] = {"role": "assistant"}
                finish_reason: str | None = None
                try:
                    async for kind, payload in self._stream_completion():
                        if kind == "text":
                            yield payload
                        else:
                            message, finish_reason = payload
                except Exception as e:
                    logger.error(f"[LLM]: API error: {e}")
                    yield "Sorry, I ran into an error with the LLM request."
                    yield None
                    break

                logger.debug(message)
                self.context.messages.append(message)

                if self.barge_in.is_set():
                    self.context.interrupt()
                    logger.info("[LLM]: Barge-in during/after LLM call — aborting turn.")
                    break

                tcs = message.get("tool_calls") or []
                if finish_reason == "tool_calls" and tcs:
                    for tc in tcs:
                        if self.barge_in.is_set():
                            self.context.interrupt()
                            logger.info("[LLM]: Barge-in mid-tool-chain — aborting.")
                            break

                        tool_name = tc["function"]["name"]
                        result = await self.tools.execute(
                            tool_name, tc["function"]["arguments"]
                        )
                        if self.barge_in.is_set():
                            self.context.interrupt()
                            logger.info("[LLM]: Barge-in after tool result — aborting.")
                            break

                        self.context.add_tool_result(tc["id"], tool_name, result)
                else:
                    yield None
                    break
