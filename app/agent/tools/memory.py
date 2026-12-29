from typing import Any

from loguru import logger
from mem0 import AsyncMemoryClient

from app.agent.tools.base import Tool
from app.core.config import settings

_memory_client: AsyncMemoryClient | None = None


def _get_client() -> AsyncMemoryClient:
    global _memory_client
    if _memory_client is None:
        _memory_client = AsyncMemoryClient(settings.MEM0_API_KEY)
    return _memory_client


class StoreMemoryTool(Tool):
    name = "store_memory"
    description = (
        "Permanently store an important fact, preference, or piece of information "
        "about the user for future conversations. Use this when the user shares "
        "something personal, a preference, or an important detail you should remember."
    )
    parameters = {
        "type": "object",
        "properties": {
            "content": {
                "type": "string",
                "description": "The fact, preference, or information to remember about the user.",
            }
        },
        "required": ["content"],
    }

    async def execute(self, params: dict[str, Any]):
        content = params["content"]
        try:
            await _get_client().add(content, user_id=settings.USER_ID)
            logger.debug(f"[Memory]: Stored → {content[:80]}")
            return "Memory stored successfully."
        except Exception as e:
            logger.warning(f"[Memory]: store failed: {e}")
            return f"Memory store failed: {e}"


class RecallMemoryTool(Tool):
    name = "recall_memory"
    description = (
        "Search long-term memory for facts or preferences about the user. "
        "Use this before answering personal questions to check if you already know "
        "relevant context."
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "What to search for in long-term memory.",
            },
            "limit": {
                "type": "integer",
                "description": "No. of results (1-10)",
                "minimum": 1,
                "maximum": 10,
            },
        },
        "required": ["query"],
    }

    async def execute(self, params: dict[str, Any]):
        query = params["query"]
        limit = params.get("limit") or 5

        try:
            results = await _get_client().search(
                query, filters={"user_id": settings.USER_ID}, limit=limit
            )
            memories = [r["memory"] for r in (results.get("results") or [])]
            if not memories:
                return "Could not recall anything. Results: None"
            logger.debug(f"[Memory]: Recalled {len(memories)} entries for '{query}'")
            return "\n".join(f"- {m}" for m in memories)
        except Exception as e:
            logger.warning(f"[Memory]: recall failed: {e}")
            return f"Memory recall failed: {e}"
