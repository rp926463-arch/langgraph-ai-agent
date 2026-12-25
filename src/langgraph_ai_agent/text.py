"""Text extraction helpers for multimodal / provider-specific message content."""

from __future__ import annotations

from typing import Any


def extract_text(content: Any) -> str:
    """Normalize message content that may be str, dict, or list of parts."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return content.get("text", "") or ""
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    return str(content)
