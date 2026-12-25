"""Factory for LangGraph checkpointers."""

from __future__ import annotations

from typing import Any

from langgraph_ai_agent.config import Settings
from langgraph_ai_agent.persistence.base import CheckpointerProvider
from langgraph_ai_agent.persistence.memory import MemoryCheckpointerProvider
from langgraph_ai_agent.persistence.sqlite import SqliteCheckpointerProvider


class CheckpointerFactory:
    _REGISTRY: dict[str, type[CheckpointerProvider]] = {
        "sqlite": SqliteCheckpointerProvider,
        "memory": MemoryCheckpointerProvider,
    }

    @classmethod
    def create(cls, settings: Settings) -> Any:
        key = settings.checkpointer_backend.lower()
        try:
            provider_cls = cls._REGISTRY[key]
        except KeyError as exc:
            known = ", ".join(sorted(cls._REGISTRY))
            raise ValueError(
                f"Unknown CHECKPOINTER_BACKEND={settings.checkpointer_backend!r}. "
                f"Known: {known}"
            ) from exc
        return provider_cls(settings).create()
