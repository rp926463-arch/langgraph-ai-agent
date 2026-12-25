"""FAISS vector store backend."""

from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore

from langgraph_ai_agent.vectorstores.base import VectorStoreBackend


class FaissVectorStoreBackend(VectorStoreBackend):
    @property
    def _dir(self) -> Path:
        assert self.settings.faiss_dir is not None
        return self.settings.faiss_dir

    @property
    def metadata_path(self) -> Path:
        return self._dir / "index_meta.json"

    def exists(self) -> bool:
        return (self._dir / "index.faiss").exists()

    def load(self) -> VectorStore:
        try:
            from langchain_community.vectorstores import FAISS
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                'FAISS requires the [rag] extra: pip install "langgraph-ai-agent[rag]"'
            ) from exc

        self.assert_compatible()
        return FAISS.load_local(
            folder_path=str(self._dir),
            embeddings=self.embeddings,
            allow_dangerous_deserialization=True,
        )

    def create(self, documents: list[Document]) -> VectorStore:
        try:
            from langchain_community.vectorstores import FAISS
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                'FAISS requires the [rag] extra: pip install "langgraph-ai-agent[rag]"'
            ) from exc

        self._dir.mkdir(parents=True, exist_ok=True)
        store = FAISS.from_documents(documents, self.embeddings)
        store.save_local(str(self._dir))
        self.write_metadata()
        return store

    def add_documents(self, store: VectorStore, documents: list[Document]) -> VectorStore:
        store.add_documents(documents)
        store.save_local(str(self._dir))  # type: ignore[attr-defined]
        self.write_metadata()
        return store
