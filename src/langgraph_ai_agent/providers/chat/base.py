"""Chat model provider ABC."""

from __future__ import annotations

from abc import ABC, abstractmethod

from langchain_core.language_models.chat_models import BaseChatModel

from langgraph_ai_agent.config import Settings


class ChatModelProvider(ABC):
    """Creates a LangChain chat model for a given settings object."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @abstractmethod
    def create_chat_model(self) -> BaseChatModel:
        """Return a configured chat model instance."""
