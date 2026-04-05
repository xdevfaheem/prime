from typing import Any

from tavily import AsyncTavilyClient

from app.agent.tools.base import Tool
from app.core.config import settings


class WebSearchTool(Tool):
    name = "web_search"
    description = (
        "Search the web for current information, news, facts, or anything "
        "that may be beyond your training knowledge."
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The search query to look up on the web.",
            },
            "count": {
                "type": "integer",
                "description": "Results (1-10)",
                "minimum": 1,
                "maximum": 10,
            },
        },
        "required": ["query"],
    }

    async def execute(self, params: dict[str, Any]) -> str:
        query: str = params["query"]
        count: int | None = params.get("count")
        n = min(max(count or 5, 1), 10)

        try:
            client = AsyncTavilyClient(api_key=settings.TAVILY_API_KEY)
            result = await client.search(query, max_results=n, search_depth="basic")

            snippets = [r.get("content", "") for r in result.get("results", [])]
            combined = "\n\n".join(s for s in snippets if s)
            return combined[:1500] if combined else "No results found."
        except Exception as e:
            return f"Search failed: {e}"
