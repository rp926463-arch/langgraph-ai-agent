"""Google Gemini chat provider."""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel

from langgraph_ai_agent.providers.chat.base import ChatModelProvider


class GeminiChatProvider(ChatModelProvider):
    def create_chat_model(self) -> BaseChatModel:
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "Gemini chat requires the [gemini] extra: "
                'pip install "langgraph-ai-agent[gemini]"'
            ) from exc

        kwargs: dict = {"model": self.settings.llm_model}
        if self.settings.google_api_key:
            kwargs["google_api_key"] = self.settings.google_api_key
        return ChatGoogleGenerativeAI(**kwargs)
