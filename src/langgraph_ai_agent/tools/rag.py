"""RAG retrieval tool."""

from __future__ import annotations

from langchain_core.tools import tool

from langgraph_ai_agent.rag.service import RagService


def build_rag_tool(rag: RagService):
    @tool
    def rag_tool(query: str) -> str:
        """
        Retrieve relevant information from the PDF document.

        Use this tool when the user asks factual or conceptual questions
        that may be answered using the stored PDF documents.

        Args:
            query: The question or search query used to retrieve PDF content.
        """
        return rag.retrieve(query)

    return rag_tool
