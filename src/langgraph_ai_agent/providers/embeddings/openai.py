"""OpenAI embeddings provider."""

from __future__ import annotations

from langchain_core.embeddings import Embeddings

from langgraph_ai_agent.providers.embeddings.base import EmbeddingsProvider


class OpenAIEmbeddingsProvider(EmbeddingsProvider):
    def create_embeddings(self) -> Embeddings:
        try:
            from langchain_openai import OpenAIEmbeddings
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "OpenAI embeddings require the [openai] extra: "
                'pip install "langgraph-ai-agent[openai]"'
            ) from exc

        kwargs: dict = {"model": self.settings.embeddings_model}
        if self.settings.openai_api_key:
            kwargs["api_key"] = self.settings.openai_api_key
        return OpenAIEmbeddings(**kwargs)
