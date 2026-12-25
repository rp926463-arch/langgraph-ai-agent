"""Build the enabled tool list from settings."""

from __future__ import annotations

from typing import Any

from langgraph_ai_agent.config import Settings
from langgraph_ai_agent.logging_config import get_logger
from langgraph_ai_agent.rag.service import RagService
from langgraph_ai_agent.tools.purchase import build_purchase_tool
from langgraph_ai_agent.tools.rag import build_rag_tool
from langgraph_ai_agent.tools.search import build_search_tool
from langgraph_ai_agent.tools.stock import build_stock_tool

logger = get_logger(__name__)


class ToolRegistry:
    def __init__(self, settings: Settings, rag: RagService | None = None) -> None:
        self.settings = settings
        self.rag = rag

    def build(self) -> list[Any]:
        tools: list[Any] = []
        if self.settings.tool_search_enabled:
            tools.append(build_search_tool(self.settings))
            logger.debug("Enabled tool: search")
        if self.settings.tool_stock_enabled:
            tools.append(build_stock_tool(self.settings))
            logger.debug("Enabled tool: stock")
        if self.settings.tool_rag_enabled:
            if self.rag is None:
                raise ValueError("RAG tool enabled but RagService was not provided")
            tools.append(build_rag_tool(self.rag))
            logger.debug("Enabled tool: rag")
        if self.settings.tool_purchase_enabled:
            tools.append(build_purchase_tool())
            logger.debug("Enabled tool: purchase")
        return tools
