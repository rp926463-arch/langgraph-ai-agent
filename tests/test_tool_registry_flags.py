from langgraph_ai_agent.config import Settings
from langgraph_ai_agent.tools.registry import ToolRegistry


class _FakeRag:
    def retrieve(self, query: str) -> str:
        return "ok"


def test_all_tools_enabled(monkeypatch):
    settings = Settings(
        tool_search_enabled=True,
        tool_stock_enabled=True,
        tool_rag_enabled=True,
        tool_purchase_enabled=True,
        tavily_api_key="tvly-test",
    )

    # Avoid requiring real Tavily network during construction
    monkeypatch.setattr(
        "langgraph_ai_agent.tools.registry.build_search_tool",
        lambda _s: type("T", (), {"name": "tavily_search"})(),
    )

    tools = ToolRegistry(settings=settings, rag=_FakeRag()).build()  # type: ignore[arg-type]
    names = {getattr(t, "name", None) or getattr(t, "__name__", None) for t in tools}
    assert len(tools) == 4
    assert "get_stock_price" in names
    assert "rag_tool" in names
    assert "purchase_stock" in names


def test_tools_can_be_disabled(monkeypatch):
    settings = Settings(
        tool_search_enabled=False,
        tool_stock_enabled=False,
        tool_rag_enabled=False,
        tool_purchase_enabled=True,
    )
    tools = ToolRegistry(settings=settings, rag=None).build()
    assert len(tools) == 1
    assert tools[0].name == "purchase_stock"
