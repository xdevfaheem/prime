import asyncio
import uuid
from typing import AsyncGenerator

from loguru import logger
from openai import OpenAI

from app.agent.context import AgentContext
from app.agent.tools.registry import ToolRegistry
from app.core.config import settings
from app.core.utils import _chunk_response


class Agent:
    def __init__(self, transcript_q: asyncio.Queue, barge_in: asyncio.Event):
        self.transcript_q = transcript_q
        self.barge_in = barge_in
        self.session_id = f"prime_session_{uuid.uuid1()}"
        # openai + openai-compatible providers client
        self.client = OpenAI(
            api_key=settings.LLM_API_KEY,
            base_url=settings.LLM_API_BASE,
            max_retries=3,
            timeout=20,
        )

        # load whole context (sys prompt (identity, agent files, agent skills) + history), memory will be loaded lazily
        self.context = AgentContext(settings.WORKSPACE_DIR_PATH)
        self.tools = ToolRegistry()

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

                try:
                    response = self.client.chat.completions.create(
                        model=settings.LLM_ID,
                        messages=self.context.get_messages(),
                        tools=self.tools.get_definitions(),
                        tool_choice="auto",
                        extra_body={
                            "reasoning": {
                                "enablede": True,
                                "effort": settings.LLM_REASONING_EFFORT,
                                "summary": "auto",
                            },
                            "session_id": self.session_id,  # sticky session for better prompt caching
                        },
                    )
                except Exception as e:
                    logger.error(f"[LLM]: API error: {e}")
                    yield "Sorry, I ran into an error with LLM request. Please try again."
                    yield None
                    break

                choice = response.choices[0]
                message = choice.message
                finish_reason = choice.finish_reason

                logger.debug(message)
                self.context.add_assistant_message(message)

                if self.barge_in.is_set():
                    self.context.interrupt()
                    logger.info("[LLM]: Barge-in after LLM call — aborting turn.")
                    break

                if finish_reason == "tool_calls" and message.tool_calls:
                    # narrate the action
                    if message.content:
                        yield message.content.strip()

                    for tool in message.tool_calls:
                        if self.barge_in.is_set():
                            self.context.interrupt()
                            logger.info("[LLM]: Barge-in mid-tool-chain — aborting.")
                            break

                        tool_name = tool.function.name
                        logger.info(
                            f"[LLM]: -> {tool_name}({str(tool.function.arguments)[:80]})"
                        )
                        result = await self.tools.execute(
                            tool_name, tool.function.arguments
                        )
                        logger.info(
                            f"[LLM]: <- Result of the {tool_name}. {str(result)}"
                        )
                        if self.barge_in.is_set():
                            self.context.interrupt()
                            logger.info("[LLM]: Barge-in after tool result — aborting.")
                            break

                        self.context.add_tool_result(tool.id, tool_name, result)
                else:
                    final_text = (message.content or "").strip()
                    if final_text:
                        for chunk in _chunk_response(final_text):
                            if self.barge_in.is_set():
                                self.context.interrupt()
                                logger.info(
                                    "[LLM]: Barge-in while yield response, aborting."
                                )
                                break
                            yield chunk
                    yield None
                    break
