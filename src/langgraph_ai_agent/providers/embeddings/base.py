"""Embeddings provider ABC."""

from __future__ import annotations

from abc import ABC, abstractmethod

from langchain_core.embeddings import Embeddings

from langgraph_ai_agent.config import Settings


class EmbeddingsProvider(ABC):
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @abstractmethod
    def create_embeddings(self) -> Embeddings:
        """Return a configured embeddings instance."""

    @property
    def model_id(self) -> str:
        """Stable id stored in vector-index metadata for mismatch detection."""
        return f"{self.settings.embeddings_provider}:{self.settings.embeddings_model}"
