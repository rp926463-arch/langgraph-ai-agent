"""Composition root: wire factories into a runnable app context."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langgraph_ai_agent.agent.graph import AgentGraphBuilder
from langgraph_ai_agent.config import Settings, get_settings
from langgraph_ai_agent.logging_config import configure_logging, get_logger
from langgraph_ai_agent.persistence.factory import CheckpointerFactory
from langgraph_ai_agent.providers.chat.factory import ChatModelFactory
from langgraph_ai_agent.providers.embeddings.factory import EmbeddingsFactory
from langgraph_ai_agent.rag.service import RagService
from langgraph_ai_agent.services.threads import ThreadService
from langgraph_ai_agent.tools.registry import ToolRegistry
from langgraph_ai_agent.vectorstores.factory import VectorStoreFactory

logger = get_logger(__name__)


@dataclass
class AppContext:
    settings: Settings
    agent: Any
    checkpointer: Any
    rag: RagService | None
    threads: ThreadService


def build_app(settings: Settings | None = None) -> AppContext:
    """Construct LLM, embeddings, checkpointer, RAG, tools, and compiled graph."""
    configure_logging()
    settings = (settings or get_settings()).resolve_paths()
    settings.apply_tracing_env()

    llm = ChatModelFactory.create(settings)
    embeddings_provider = EmbeddingsFactory.create_provider(settings)
    embeddings = embeddings_provider.create_embeddings()
    embeddings_model_id = embeddings_provider.model_id
    checkpointer = CheckpointerFactory.create(settings)

    rag: RagService | None = None
    if settings.tool_rag_enabled:
        vector_store = VectorStoreFactory.create(
            settings,
            embeddings=embeddings,
            embeddings_model_id=embeddings_model_id,
        )
        rag = RagService(store=vector_store, embeddings=embeddings, settings=settings)

    tools = ToolRegistry(settings=settings, rag=rag).build()
    agent = AgentGraphBuilder(
        llm=llm,
        tools=tools,
        checkpointer=checkpointer,
        settings=settings,
    ).compile()
    threads = ThreadService(agent=agent, checkpointer=checkpointer)

    logger.info(
        "App ready (llm=%s/%s, embeddings=%s/%s, checkpointer=%s, vector=%s, tools=%s)",
        settings.llm_provider,
        settings.llm_model,
        settings.embeddings_provider,
        settings.embeddings_model,
        settings.checkpointer_backend,
        settings.vector_store_backend,
        len(tools),
    )
    return AppContext(
        settings=settings,
        agent=agent,
        checkpointer=checkpointer,
        rag=rag,
        threads=threads,
    )
