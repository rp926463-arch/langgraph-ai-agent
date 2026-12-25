"""Checkpointer provider ABC."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from langgraph_ai_agent.config import Settings


class CheckpointerProvider(ABC):
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @abstractmethod
    def create(self) -> Any:
        """Return a LangGraph checkpointer instance."""
