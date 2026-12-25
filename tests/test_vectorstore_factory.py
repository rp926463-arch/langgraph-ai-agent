from pathlib import Path

import pytest

from langgraph_ai_agent.config import Settings
from langgraph_ai_agent.vectorstores.chroma_store import ChromaVectorStoreBackend
from langgraph_ai_agent.vectorstores.factory import VectorStoreFactory
from langgraph_ai_agent.vectorstores.faiss_store import FaissVectorStoreBackend


class _FakeEmbeddings:
    def embed_documents(self, texts):
        return [[0.1] * 8 for _ in texts]

    def embed_query(self, text):
        return [0.1] * 8


def test_vectorstore_factory_faiss(tmp_path: Path):
    settings = Settings(vector_store_backend="faiss", data_dir=tmp_path).resolve_paths()
    backend = VectorStoreFactory.create(
        settings, embeddings=_FakeEmbeddings(), embeddings_model_id="test:model"
    )
    assert isinstance(backend, FaissVectorStoreBackend)
    assert backend.metadata_path.parent == settings.faiss_dir


def test_vectorstore_factory_chroma(tmp_path: Path):
    settings = Settings(vector_store_backend="chroma", data_dir=tmp_path).resolve_paths()
    backend = VectorStoreFactory.create(
        settings, embeddings=_FakeEmbeddings(), embeddings_model_id="test:model"
    )
    assert isinstance(backend, ChromaVectorStoreBackend)


def test_vectorstore_metadata_mismatch(tmp_path: Path):
    settings = Settings(vector_store_backend="faiss", data_dir=tmp_path).resolve_paths()
    backend = VectorStoreFactory.create(
        settings, embeddings=_FakeEmbeddings(), embeddings_model_id="a:model"
    )
    assert settings.faiss_dir is not None
    settings.faiss_dir.mkdir(parents=True, exist_ok=True)
    (settings.faiss_dir / "index.faiss").write_bytes(b"fake")
    backend.write_metadata()

    other = VectorStoreFactory.create(
        settings, embeddings=_FakeEmbeddings(), embeddings_model_id="b:model"
    )
    with pytest.raises(ValueError, match="embeddings mismatch"):
        other.assert_compatible()
