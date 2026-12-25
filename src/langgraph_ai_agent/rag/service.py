"""PDF ingest + retrieval service."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.embeddings import Embeddings

from langgraph_ai_agent.config import Settings
from langgraph_ai_agent.logging_config import get_logger
from langgraph_ai_agent.vectorstores.base import VectorStoreBackend

logger = get_logger(__name__)


class RagService:
    def __init__(
        self,
        store: VectorStoreBackend,
        embeddings: Embeddings,
        settings: Settings,
    ) -> None:
        self.store = store
        self.embeddings = embeddings
        self.settings = settings
        self._retriever: Any | None = None

    def ingest_document(self, file_path: str | Path) -> dict[str, Any]:
        """Load a PDF, chunk it, and add it to the vector index."""
        try:
            from langchain_community.document_loaders import PyPDFLoader
            from langchain_text_splitters import RecursiveCharacterTextSplitter
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                'RAG requires the [rag] extra: pip install "langgraph-ai-agent[rag]"'
            ) from exc

        path = Path(file_path)
        loader = PyPDFLoader(str(path))
        docs = loader.load()
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.settings.rag_chunk_size,
            chunk_overlap=self.settings.rag_chunk_overlap,
        )
        chunks = splitter.split_documents(docs)

        if not chunks:
            return {
                "status": "error",
                "message": "No text could be extracted from this PDF.",
                "file": path.name,
            }

        self.store.assert_compatible()
        if self.store.exists():
            vector_store = self.store.load()
            vector_store = self.store.add_documents(vector_store, chunks)
        else:
            vector_store = self.store.create(chunks)

        self._retriever = self.store.as_retriever(vector_store)
        logger.info("Ingested %s (%s chunks)", path.name, len(chunks))
        return {
            "status": "ok",
            "file": path.name,
            "pages": len(docs),
            "chunks": len(chunks),
        }

    def get_retriever(self) -> Any:
        if self._retriever is not None:
            return self._retriever
        if not self.store.exists():
            raise FileNotFoundError("No PDF has been indexed yet. Upload a PDF first.")
        self.store.assert_compatible()
        vector_store = self.store.load()
        self._retriever = self.store.as_retriever(vector_store)
        return self._retriever

    def retrieve(self, query: str) -> str:
        try:
            documents = self.get_retriever().invoke(query)
        except FileNotFoundError as exc:
            return str(exc)

        if not documents:
            return "No relevant information was found in the PDF."

        formatted: list[str] = []
        for index, document in enumerate(documents, start=1):
            source = document.metadata.get("source", "Unknown source")
            page = document.metadata.get("page", "Unknown page")
            formatted.append(
                f"Document {index}\n"
                f"Source: {source}\n"
                f"Page: {page}\n"
                f"Content: {document.page_content}"
            )
        return "\n\n".join(formatted)
