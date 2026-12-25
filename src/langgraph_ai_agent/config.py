"""Application settings loaded from environment / `.env`."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Project root: .../langgraph-ai-agent (parents: package dir -> src -> root)
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_DATA_DIR = _PROJECT_ROOT / "data"


class Settings(BaseSettings):
    """Central configuration for providers, tools, and data paths."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Providers
    llm_provider: Literal["gemini", "openai"] = "gemini"
    llm_model: str = "gemini-3.5-flash-lite"
    embeddings_provider: Literal["gemini", "openai"] = "gemini"
    embeddings_model: str = "gemini-embedding-001"
    checkpointer_backend: Literal["sqlite", "memory"] = "sqlite"
    vector_store_backend: Literal["faiss", "chroma"] = "faiss"

    # API keys
    google_api_key: str | None = None
    openai_api_key: str | None = None
    tavily_api_key: str | None = None
    alpha_vantage_api_key: str | None = None

    # Tool toggles
    tool_search_enabled: bool = True
    tool_stock_enabled: bool = True
    tool_rag_enabled: bool = True
    tool_purchase_enabled: bool = True

    # LangSmith / LangChain tracing
    langchain_tracing_v2: bool = False
    langchain_api_key: str | None = None
    langchain_project: str = "langgraph-ai-agent"

    # Paths
    data_dir: Path = Field(default_factory=lambda: _DEFAULT_DATA_DIR)
    sqlite_db_path: Path | None = None
    faiss_dir: Path | None = None
    chroma_dir: Path | None = None
    upload_dir: Path | None = None

    # RAG chunking
    rag_chunk_size: int = 1000
    rag_chunk_overlap: int = 200
    rag_top_k: int = 4

    def resolve_paths(self) -> Settings:
        """Ensure data directories exist and fill default path fields."""
        data = self.data_dir.expanduser().resolve()
        data.mkdir(parents=True, exist_ok=True)

        if self.sqlite_db_path is None:
            object.__setattr__(self, "sqlite_db_path", data / "chatbot.db")
        if self.faiss_dir is None:
            object.__setattr__(self, "faiss_dir", data / "faiss")
        if self.chroma_dir is None:
            object.__setattr__(self, "chroma_dir", data / "chroma")
        if self.upload_dir is None:
            object.__setattr__(self, "upload_dir", data / "uploads")

        assert self.sqlite_db_path is not None
        assert self.faiss_dir is not None
        assert self.chroma_dir is not None
        assert self.upload_dir is not None

        self.sqlite_db_path.parent.mkdir(parents=True, exist_ok=True)
        self.faiss_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        return self

    def apply_tracing_env(self) -> None:
        """Propagate LangSmith settings into process env for LangChain."""
        import os

        os.environ["LANGCHAIN_TRACING_V2"] = "true" if self.langchain_tracing_v2 else "false"
        os.environ["LANGCHAIN_PROJECT"] = self.langchain_project
        if self.langchain_api_key:
            os.environ["LANGCHAIN_API_KEY"] = self.langchain_api_key
        if self.google_api_key:
            os.environ.setdefault("GOOGLE_API_KEY", self.google_api_key)
        if self.openai_api_key:
            os.environ.setdefault("OPENAI_API_KEY", self.openai_api_key)
        if self.tavily_api_key:
            os.environ.setdefault("TAVILY_API_KEY", self.tavily_api_key)


def get_settings() -> Settings:
    """Load settings and resolve default data paths."""
    return Settings().resolve_paths()
