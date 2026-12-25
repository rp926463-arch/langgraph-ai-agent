"""Compile the LangGraph agent."""

from __future__ import annotations

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.graph import START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from langgraph_ai_agent.agent.nodes import ChatNode
from langgraph_ai_agent.config import Settings
from langgraph_ai_agent.state import ChatState


class AgentGraphBuilder:
    def __init__(
        self,
        llm: BaseChatModel,
        tools: list[BaseTool],
        checkpointer: Any,
        settings: Settings,
    ) -> None:
        self.llm = llm
        self.tools = tools
        self.checkpointer = checkpointer
        self.settings = settings

    def compile(self) -> Any:
        chat_node = ChatNode(self.llm, self.tools)
        graph = StateGraph(ChatState)
        graph.add_node("chat_node", chat_node)
        if self.tools:
            graph.add_node("tools", ToolNode(self.tools))
            graph.add_edge(START, "chat_node")
            graph.add_conditional_edges("chat_node", tools_condition)
            graph.add_edge("tools", "chat_node")
        else:
            graph.add_edge(START, "chat_node")
        return graph.compile(checkpointer=self.checkpointer)
