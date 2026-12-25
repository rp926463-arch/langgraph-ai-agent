"""SQLite checkpointer for durable conversation threads."""

from __future__ import annotations

import sqlite3
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver

from langgraph_ai_agent.persistence.base import CheckpointerProvider


class SqliteCheckpointerProvider(CheckpointerProvider):
    def create(self) -> Any:
        assert self.settings.sqlite_db_path is not None
        conn = sqlite3.connect(
            database=str(self.settings.sqlite_db_path),
            check_same_thread=False,
        )
        return SqliteSaver(conn=conn)
