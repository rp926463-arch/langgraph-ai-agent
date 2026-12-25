"""OpenAI chat provider."""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel

from langgraph_ai_agent.providers.chat.base import ChatModelProvider


class OpenAIChatProvider(ChatModelProvider):
    def create_chat_model(self) -> BaseChatModel:
        try:
            from langchain_openai import ChatOpenAI
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "OpenAI chat requires the [openai] extra: "
                'pip install "langgraph-ai-agent[openai]"'
            ) from exc

        kwargs: dict = {"model": self.settings.llm_model}
        if self.settings.openai_api_key:
            kwargs["api_key"] = self.settings.openai_api_key
        return ChatOpenAI(**kwargs)
