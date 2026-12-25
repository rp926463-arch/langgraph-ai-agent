"""Stock quote tool (Alpha Vantage)."""

from __future__ import annotations

import requests
from langchain_core.tools import tool

from langgraph_ai_agent.config import Settings


def build_stock_tool(settings: Settings):
    api_key = settings.alpha_vantage_api_key

    @tool
    def get_stock_price(symbol: str) -> dict:
        """Fetch the latest stock price for a ticker symbol using Alpha Vantage."""
        if not api_key:
            return {"error": "ALPHA_VANTAGE_API_KEY is not set"}

        response = requests.get(
            "https://www.alphavantage.co/query",
            params={
                "function": "GLOBAL_QUOTE",
                "symbol": symbol,
                "apikey": api_key,
            },
            timeout=30,
        )
        response.raise_for_status()
        return response.json()

    return get_stock_price
