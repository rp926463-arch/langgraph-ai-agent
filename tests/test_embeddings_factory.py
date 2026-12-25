import pytest

from langgraph_ai_agent.config import Settings
from langgraph_ai_agent.providers.embeddings.factory import EmbeddingsFactory
from langgraph_ai_agent.providers.embeddings.gemini import GeminiEmbeddingsProvider
from langgraph_ai_agent.providers.embeddings.openai import OpenAIEmbeddingsProvider


def test_embeddings_factory_selects_gemini():
    settings = Settings(embeddings_provider="gemini")
    provider = EmbeddingsFactory.create_provider(settings)
    assert isinstance(provider, GeminiEmbeddingsProvider)
    assert provider.model_id.startswith("gemini:")


def test_embeddings_factory_selects_openai():
    settings = Settings(embeddings_provider="openai", embeddings_model="text-embedding-3-small")
    provider = EmbeddingsFactory.create_provider(settings)
    assert isinstance(provider, OpenAIEmbeddingsProvider)


def test_embeddings_factory_unknown():
    settings = Settings()
    object.__setattr__(settings, "embeddings_provider", "nope")
    with pytest.raises(ValueError, match="Unknown EMBEDDINGS_PROVIDER"):
        EmbeddingsFactory.create_provider(settings)
