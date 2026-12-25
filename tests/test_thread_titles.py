from langchain_core.messages import AIMessage, HumanMessage

from langgraph_ai_agent.services.threads import ThreadService


def test_title_from_first_human_message():
    messages = [
        AIMessage(content="ignore"),
        HumanMessage(content="What is LangGraph?"),
    ]
    assert ThreadService.title_from_messages(messages) == "What is LangGraph?"


def test_title_truncates_long_text():
    long = "x" * 60
    title = ThreadService.title_from_messages([HumanMessage(content=long)])
    assert title.endswith("…")
    assert len(title) == 49


def test_title_default_when_empty():
    assert ThreadService.title_from_messages([]) == "New chat"
