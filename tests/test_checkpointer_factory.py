from langgraph.checkpoint.memory import MemorySaver

from langgraph_ai_agent.config import Settings
from langgraph_ai_agent.persistence.factory import CheckpointerFactory


def test_memory_checkpointer(tmp_path):
    settings = Settings(checkpointer_backend="memory", data_dir=tmp_path).resolve_paths()
    ckpt = CheckpointerFactory.create(settings)
    assert isinstance(ckpt, MemorySaver)


def test_sqlite_checkpointer(tmp_path):
    settings = Settings(checkpointer_backend="sqlite", data_dir=tmp_path).resolve_paths()
    ckpt = CheckpointerFactory.create(settings)
    assert ckpt is not None
    assert settings.sqlite_db_path is not None
    assert settings.sqlite_db_path.parent.exists()
