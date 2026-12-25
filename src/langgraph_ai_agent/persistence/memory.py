"""In-memory checkpointer (tests / smoke)."""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import MemorySaver

from langgraph_ai_agent.persistence.base import CheckpointerProvider


class MemoryCheckpointerProvider(CheckpointerProvider):
    def create(self) -> Any:
        return MemorySaver()
