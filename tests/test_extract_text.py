from langgraph_ai_agent.text import extract_text


def test_extract_text_str():
    assert extract_text("hello") == "hello"


def test_extract_text_dict():
    assert extract_text({"text": "hi"}) == "hi"


def test_extract_text_list_parts():
    assert extract_text([{"text": "a"}, {"text": "b"}]) == "ab"


def test_extract_text_none():
    assert extract_text(None) == ""
