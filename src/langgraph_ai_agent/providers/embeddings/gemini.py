"""Google Gemini embeddings provider."""

from __future__ import annotations

from langchain_core.embeddings import Embeddings

from langgraph_ai_agent.providers.embeddings.base import EmbeddingsProvider


class GeminiEmbeddingsProvider(EmbeddingsProvider):
    def create_embeddings(self) -> Embeddings:
        try:
            from langchain_google_genai import GoogleGenerativeAIEmbeddings
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "Gemini embeddings require the [gemini] extra: "
                'pip install "langgraph-ai-agent[gemini]"'
            ) from exc

        kwargs: dict = {"model": self.settings.embeddings_model}
        if self.settings.google_api_key:
            kwargs["google_api_key"] = self.settings.google_api_key
        return GoogleGenerativeAIEmbeddings(**kwargs)
