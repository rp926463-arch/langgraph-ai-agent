"""Factory for chat model providers."""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel

from langgraph_ai_agent.config import Settings
from langgraph_ai_agent.providers.chat.base import ChatModelProvider
from langgraph_ai_agent.providers.chat.gemini import GeminiChatProvider
from langgraph_ai_agent.providers.chat.openai import OpenAIChatProvider


class ChatModelFactory:
    """Select and instantiate a chat model from settings."""

    _REGISTRY: dict[str, type[ChatModelProvider]] = {
        "gemini": GeminiChatProvider,
        "openai": OpenAIChatProvider,
    }

    @classmethod
    def create_provider(cls, settings: Settings) -> ChatModelProvider:
        key = settings.llm_provider.lower()
        try:
            provider_cls = cls._REGISTRY[key]
        except KeyError as exc:
            known = ", ".join(sorted(cls._REGISTRY))
            raise ValueError(
                f"Unknown LLM_PROVIDER={settings.llm_provider!r}. Known: {known}"
            ) from exc
        return provider_cls(settings)

    @classmethod
    def create(cls, settings: Settings) -> BaseChatModel:
        return cls.create_provider(settings).create_chat_model()
