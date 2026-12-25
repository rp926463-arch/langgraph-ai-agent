"""Chroma vector store backend."""

from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore

from langgraph_ai_agent.vectorstores.base import VectorStoreBackend

_COLLECTION = "langgraph_ai_agent"


class ChromaVectorStoreBackend(VectorStoreBackend):
    @property
    def _dir(self) -> Path:
        assert self.settings.chroma_dir is not None
        return self.settings.chroma_dir

    @property
    def metadata_path(self) -> Path:
        return self._dir / "index_meta.json"

    def exists(self) -> bool:
        # Chroma persists under the directory; treat presence of meta or sqlite as existing
        if self.metadata_path.exists():
            return True
        return any(self._dir.glob("**/*")) and self._dir.exists() and any(self._dir.iterdir())

    def _chroma(self):
        try:
            from langchain_community.vectorstores import Chroma
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                'Chroma requires the [rag] extra: pip install "langgraph-ai-agent[rag]"'
            ) from exc
        return Chroma

    def load(self) -> VectorStore:
        self.assert_compatible()
        Chroma = self._chroma()
        return Chroma(
            collection_name=_COLLECTION,
            embedding_function=self.embeddings,
            persist_directory=str(self._dir),
        )

    def create(self, documents: list[Document]) -> VectorStore:
        Chroma = self._chroma()
        self._dir.mkdir(parents=True, exist_ok=True)
        store = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            collection_name=_COLLECTION,
            persist_directory=str(self._dir),
        )
        self.write_metadata()
        return store

    def add_documents(self, store: VectorStore, documents: list[Document]) -> VectorStore:
        store.add_documents(documents)
        persist = getattr(store, "persist", None)
        if callable(persist):
            persist()
        self.write_metadata()
        return store
