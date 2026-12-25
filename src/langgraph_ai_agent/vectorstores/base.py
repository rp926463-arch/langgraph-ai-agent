"""Vector store backend ABC."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore

from langgraph_ai_agent.config import Settings


class VectorStoreBackend(ABC):
    """Persisted vector index with embeddings-model metadata checks."""

    def __init__(
        self,
        settings: Settings,
        embeddings: Embeddings,
        embeddings_model_id: str,
    ) -> None:
        self.settings = settings
        self.embeddings = embeddings
        self.embeddings_model_id = embeddings_model_id

    @property
    @abstractmethod
    def metadata_path(self) -> Path:
        """Sidecar JSON path for index metadata."""

    @abstractmethod
    def exists(self) -> bool:
        """Whether a persisted index already exists."""

    @abstractmethod
    def load(self) -> VectorStore:
        """Load an existing index from disk."""

    @abstractmethod
    def create(self, documents: list[Document]) -> VectorStore:
        """Create a new index from documents and persist it."""

    @abstractmethod
    def add_documents(self, store: VectorStore, documents: list[Document]) -> VectorStore:
        """Add documents to an existing store and persist."""

    def as_retriever(self, store: VectorStore) -> Any:
        return store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": self.settings.rag_top_k},
        )

    def read_metadata(self) -> dict[str, str]:
        path = self.metadata_path
        if not path.exists():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    def write_metadata(self) -> None:
        path = self.metadata_path
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "embeddings_model_id": self.embeddings_model_id,
            "vector_store_backend": self.settings.vector_store_backend,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def assert_compatible(self) -> None:
        """Raise if on-disk index was built with a different embeddings/backend."""
        if not self.exists():
            return
        meta = self.read_metadata()
        if not meta:
            # Legacy index without sidecar — allow but do not write until ingest
            return
        expected_emb = self.embeddings_model_id
        expected_vs = self.settings.vector_store_backend
        actual_emb = meta.get("embeddings_model_id")
        actual_vs = meta.get("vector_store_backend")
        if actual_emb and actual_emb != expected_emb:
            raise ValueError(
                f"Vector index embeddings mismatch: index={actual_emb!r}, "
                f"config={expected_emb!r}. Wipe the index directory and re-ingest PDFs."
            )
        if actual_vs and actual_vs != expected_vs:
            raise ValueError(
                f"Vector store backend mismatch: index={actual_vs!r}, "
                f"config={expected_vs!r}. Wipe the index directory and re-ingest PDFs."
            )
