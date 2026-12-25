"""Factory for embeddings providers."""

from __future__ import annotations

from langchain_core.embeddings import Embeddings

from langgraph_ai_agent.config import Settings
from langgraph_ai_agent.providers.embeddings.base import EmbeddingsProvider
from langgraph_ai_agent.providers.embeddings.gemini import GeminiEmbeddingsProvider
from langgraph_ai_agent.providers.embeddings.openai import OpenAIEmbeddingsProvider


class EmbeddingsFactory:
    _REGISTRY: dict[str, type[EmbeddingsProvider]] = {
        "gemini": GeminiEmbeddingsProvider,
        "openai": OpenAIEmbeddingsProvider,
    }

    @classmethod
    def create_provider(cls, settings: Settings) -> EmbeddingsProvider:
        key = settings.embeddings_provider.lower()
        try:
            provider_cls = cls._REGISTRY[key]
        except KeyError as exc:
            known = ", ".join(sorted(cls._REGISTRY))
            raise ValueError(
                f"Unknown EMBEDDINGS_PROVIDER={settings.embeddings_provider!r}. "
                f"Known: {known}"
            ) from exc
        return provider_cls(settings)

    @classmethod
    def create(cls, settings: Settings) -> Embeddings:
        return cls.create_provider(settings).create_embeddings()

    @classmethod
    def model_id(cls, settings: Settings) -> str:
        return cls.create_provider(settings).model_id
