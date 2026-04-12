from typing import Any

from loguru import logger
from mem0 import AsyncMemoryClient, MemoryClient

from app.agent.tools.base import Tool
from app.core.config import settings

user_id = settings.USER_ID
memory_client = AsyncMemoryClient(settings.MEM0_API_KEY)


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
    filler_phrase = "Let me store this.."

    async def execute(self, params: dict[str, Any]):
        content = params["content"]
        try:
            await memory_client.add(content, user_id=user_id)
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
    filler_phrase = "Let me try recalling from memory"

    async def execute(self, params: dict[str, Any]):
        query = params["query"]
        limit = params.get("limit") or 5

        try:
            results = await memory_client.search(
                query, filters={"user_id": user_id}, limit=limit
            )
            memories = [r["memory"] for r in (results.get("results") or [])]
            if not memories:
                return "Could not recall anything. Results: None"
            logger.debug(f"[Memory]: Recalled {len(memories)} entries for '{query}'")
            return "\n".join(f"- {m}" for m in memories)

        except Exception as e:
            logger.warning(f"[Memory]: recall failed: {e}")
            return "Memory recall failed: {e}"


def get_all_memory() -> list[str]:
    """fetch all memories (for injecting into system prompt at startup)."""
    try:
        client = MemoryClient(settings.MEM0_API_KEY)
        results = client.get_all(
            filters={"user_id": user_id},
        )
        logger.debug(f"[MEM0]: {results}")
        return [r["memory"] for r in (results.get("results") or [])]
    except Exception as e:
        logger.warning(f"[Memory]: get_all failed: {e}")
        return []
