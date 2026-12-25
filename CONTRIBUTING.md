# Contributing

Thanks for helping improve **langgraph-ai-agent**.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
make install-all
cp .env.example .env   # add your API keys
```

## Checks

```bash
make lint
make test
make smoke   # optional live API smoke (needs keys in .env)
```

Prefer CLI before Streamlit. Use `CHECKPOINTER_BACKEND=memory` for disposable runs.

```bash
# Build + chat model ping
CHECKPOINTER_BACKEND=memory langgraph-ai-agent --check

# One-shot agent turn
CHECKPOINTER_BACKEND=memory langgraph-ai-agent -m "Say hello in one short sentence."

# Stock tool
CHECKPOINTER_BACKEND=memory langgraph-ai-agent -m "What is the stock price of AAPL? Use the stock tool."

# Search tool
CHECKPOINTER_BACKEND=memory langgraph-ai-agent -m "Search the web: top AI news today."

# HITL purchase (interactive only — not -m)
CHECKPOINTER_BACKEND=memory langgraph-ai-agent
# then: Buy 5 shares of AAPL.  → answer yes/no

# Embeddings only
python - <<'PY'
from langgraph_ai_agent.config import get_settings
from langgraph_ai_agent.providers.embeddings.factory import EmbeddingsFactory
s = get_settings()
emb = EmbeddingsFactory.create_provider(s).create_embeddings()
print(s.embeddings_model, len(emb.embed_query("ping")))
PY
```

Full module recipes (RAG ingest, direct tools, troubleshooting): **[docs/testing.md](docs/testing.md)**.

## Adding a chat provider

1. Implement `ChatModelProvider` in `src/langgraph_ai_agent/providers/chat/`.
2. Register it in `ChatModelFactory`.
3. Add an optional extra in `pyproject.toml` if new deps are required.
4. Document the `LLM_PROVIDER` / `LLM_MODEL` values in the README.
5. Add a factory unit test.

## Adding an embeddings provider

Same pattern under `providers/embeddings/` and `EmbeddingsFactory`.

## Adding a checkpointer backend

Implement `CheckpointerProvider` under `persistence/` and register it in `CheckpointerFactory`.

## Adding a vector store backend

Implement `VectorStoreBackend` under `vectorstores/` and register it in `VectorStoreFactory`.
Remember: changing embeddings model or vector backend requires wiping the on-disk index.

## Pull requests

- Keep changes focused and documented.
- Do not commit secrets, `data/chatbot.db`, or vector indexes.
- Ensure CI (`ruff` + `pytest`) passes.
