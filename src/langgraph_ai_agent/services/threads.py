"""Conversation / thread listing helpers."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage

from langgraph_ai_agent.text import extract_text


class ThreadService:
    def __init__(self, agent: Any, checkpointer: Any) -> None:
        self.agent = agent
        self.checkpointer = checkpointer

    def get_all_threads(self) -> list[str]:
        """Return thread IDs sorted by most recent checkpoint first."""
        latest_by_thread: dict[str, str] = {}

        list_fn = getattr(self.checkpointer, "list", None)
        if list_fn is None:
            return []

        for ckpt in list_fn(None):
            thread_id = ckpt.config.get("configurable", {}).get("thread_id")
            checkpoint_id = ckpt.config.get("configurable", {}).get("checkpoint_id", "")
            if not thread_id:
                continue
            if (
                thread_id not in latest_by_thread
                or checkpoint_id > latest_by_thread[thread_id]
            ):
                latest_by_thread[thread_id] = checkpoint_id

        return sorted(
            latest_by_thread.keys(),
            key=lambda tid: latest_by_thread[tid],
            reverse=True,
        )

    @staticmethod
    def title_from_messages(messages: list[Any]) -> str:
        for message in messages:
            if isinstance(message, HumanMessage):
                text = extract_text(message.content).strip().replace("\n", " ")
                if text:
                    return text[:48] + ("…" if len(text) > 48 else "")
        return "New chat"

    def get_conversation_list(self) -> list[dict[str, str]]:
        conversations: list[dict[str, str]] = []
        for thread_id in self.get_all_threads():
            state = self.agent.get_state({"configurable": {"thread_id": thread_id}})
            messages = state.values.get("messages", [])
            if not messages:
                continue
            conversations.append(
                {
                    "thread_id": thread_id,
                    "title": self.title_from_messages(messages),
                }
            )
        return conversations
