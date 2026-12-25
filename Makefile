.PHONY: install install-all lint test run smoke clean

install:
	pip install -e ".[gemini,rag,dev]"

install-all:
	pip install -e ".[all]"

lint:
	ruff check src tests apps
	ruff format --check src tests apps

format:
	ruff format src tests apps
	ruff check --fix src tests apps

test:
	pytest -q

run:
	streamlit run apps/streamlit_app/app.py

smoke:
	CHECKPOINTER_BACKEND=memory langgraph-ai-agent --check
	CHECKPOINTER_BACKEND=memory langgraph-ai-agent --thread smoke-demo -m "Say hello in one short sentence."
	CHECKPOINTER_BACKEND=memory langgraph-ai-agent --thread smoke-tools -m "What is the stock price of AAPL? Use the stock tool."

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache dist build *.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
