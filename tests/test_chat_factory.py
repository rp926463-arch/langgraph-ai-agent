import pytest

from langgraph_ai_agent.config import Settings
from langgraph_ai_agent.providers.chat.factory import ChatModelFactory
from langgraph_ai_agent.providers.chat.gemini import GeminiChatProvider
from langgraph_ai_agent.providers.chat.openai import OpenAIChatProvider


def test_chat_factory_selects_gemini():
    settings = Settings(llm_provider="gemini", llm_model="gemini-3.5-flash-lite")
    provider = ChatModelFactory.create_provider(settings)
    assert isinstance(provider, GeminiChatProvider)


def test_chat_factory_selects_openai():
    settings = Settings(llm_provider="openai", llm_model="gpt-4o-mini")
    provider = ChatModelFactory.create_provider(settings)
    assert isinstance(provider, OpenAIChatProvider)


def test_chat_factory_unknown():
    settings = Settings()
    object.__setattr__(settings, "llm_provider", "nope")
    with pytest.raises(ValueError, match="Unknown LLM_PROVIDER"):
        ChatModelFactory.create_provider(settings)
