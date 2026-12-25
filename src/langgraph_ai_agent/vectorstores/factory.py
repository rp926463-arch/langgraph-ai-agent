"""Factory for vector store backends."""

from __future__ import annotations

from langchain_core.embeddings import Embeddings

from langgraph_ai_agent.config import Settings
from langgraph_ai_agent.providers.embeddings.factory import EmbeddingsFactory
from langgraph_ai_agent.vectorstores.base import VectorStoreBackend
from langgraph_ai_agent.vectorstores.chroma_store import ChromaVectorStoreBackend
from langgraph_ai_agent.vectorstores.faiss_store import FaissVectorStoreBackend


class VectorStoreFactory:
    _REGISTRY: dict[str, type[VectorStoreBackend]] = {
        "faiss": FaissVectorStoreBackend,
        "chroma": ChromaVectorStoreBackend,
    }

    @classmethod
    def create(
        cls,
        settings: Settings,
        embeddings: Embeddings,
        embeddings_model_id: str | None = None,
    ) -> VectorStoreBackend:
        key = settings.vector_store_backend.lower()
        try:
            backend_cls = cls._REGISTRY[key]
        except KeyError as exc:
            known = ", ".join(sorted(cls._REGISTRY))
            raise ValueError(
                f"Unknown VECTOR_STORE_BACKEND={settings.vector_store_backend!r}. "
                f"Known: {known}"
            ) from exc
        model_id = embeddings_model_id or EmbeddingsFactory.model_id(settings)
        return backend_cls(
            settings=settings,
            embeddings=embeddings,
            embeddings_model_id=model_id,
        )
