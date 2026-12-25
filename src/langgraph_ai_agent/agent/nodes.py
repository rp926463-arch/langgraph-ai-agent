"""Graph node implementations."""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import SystemMessage
from langchain_core.tools import BaseTool

from langgraph_ai_agent.agent.prompts import SYSTEM_PROMPT
from langgraph_ai_agent.state import ChatState


class ChatNode:
    """LLM node that can answer directly or call tools."""

    def __init__(self, llm: BaseChatModel, tools: list[BaseTool]) -> None:
        self._llm_with_tools = llm.bind_tools(tools) if tools else llm

    def __call__(self, state: ChatState) -> dict:
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            *state["messages"],
        ]
        response = self._llm_with_tools.invoke(messages)
        return {"messages": [response]}
