"""Web search tool (Tavily)."""

from __future__ import annotations

from typing import Any

from langgraph_ai_agent.config import Settings


def build_search_tool(settings: Settings) -> Any:
    from langchain_tavily import TavilySearch

    if settings.tavily_api_key:
        # Ensure client sees the key even if only Settings loaded it
        import os

        os.environ.setdefault("TAVILY_API_KEY", settings.tavily_api_key)

    return TavilySearch(
        max_results=5,
        topic="general",
        search_depth="advanced",
    )
