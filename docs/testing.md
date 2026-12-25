# Testing guide — CLI module checks

Prefer **CLI smoke checks** before Streamlit. Activate the venv, keep keys in `.env`, and use `CHECKPOINTER_BACKEND=memory` for disposable runs (no SQLite side effects).

```bash
source .venv/bin/activate
```

## Quick suite

```bash
make smoke
```

Runs:

1. `langgraph-ai-agent --check` — build + chat model ping  
2. Plain agent reply (no tools)  
3. Stock tool path (`get_stock_price`)

```bash
make test    # unit tests (no live API)
make lint
make run     # Streamlit UI (last)
```

## CLI entrypoint

```text
langgraph-ai-agent [--thread ID] [--check] [-m MESSAGE]
```

| Flag | Purpose |
|------|---------|
| `--check` | Build app + one-shot chat model invoke (`OK`) |
| `-m` / `--message` | Single agent turn, then exit |
| `--thread` | Checkpoint thread id (default `cli-demo`) |
| *(no args)* | Interactive REPL (HITL Approve/Reject works here) |

Non-interactive `-m` **cannot** complete HITL purchases (interrupt needs the REPL).

---

## 1. Settings / bootstrap

Confirms providers, model names, and wiring.

```bash
CHECKPOINTER_BACKEND=memory langgraph-ai-agent --check
```

Expected:

```text
ok build llm=gemini/gemini-3.5-flash-lite checkpointer=memory
ok chat_check: OK
```

Direct Python:

```bash
python - <<'PY'
from langgraph_ai_agent.config import get_settings
from langgraph_ai_agent.bootstrap import build_app

s = get_settings()
print(s.llm_provider, s.llm_model)
print(s.embeddings_provider, s.embeddings_model)
app = build_app()
print("tools wired via bootstrap OK")
PY
```

---

## 2. Chat model only

Bypasses tools / graph.

```bash
python - <<'PY'
from langgraph_ai_agent.config import get_settings
from langgraph_ai_agent.providers.chat.factory import ChatModelFactory
from langgraph_ai_agent.text import extract_text

s = get_settings()
llm = ChatModelFactory.create(s)
r = llm.invoke("Reply with exactly: OK")
print(extract_text(getattr(r, "content", r)))
PY
```

Override model without editing `.env`:

```bash
LLM_MODEL=gemini-3.5-flash-lite python - <<'PY'
# same snippet as above
from langgraph_ai_agent.config import get_settings
from langgraph_ai_agent.providers.chat.factory import ChatModelFactory
from langgraph_ai_agent.text import extract_text
llm = ChatModelFactory.create(get_settings())
print(extract_text(llm.invoke("Say hi in one word.").content))
PY
```

---

## 3. Embeddings only

```bash
python - <<'PY'
from langgraph_ai_agent.config import get_settings
from langgraph_ai_agent.providers.embeddings.factory import EmbeddingsFactory

s = get_settings()
emb = EmbeddingsFactory.create_provider(s).create_embeddings()
vec = emb.embed_query("attention is all you need")
print("model=", s.embeddings_model, "dim=", len(vec))
PY
```

Expected dim for `gemini-embedding-001`: **3072**.

If you change `EMBEDDINGS_MODEL`, wipe `data/faiss/` (or `data/chroma/`) and re-ingest PDFs.

---

## 4. Agent graph (plain chat, no tools)

```bash
CHECKPOINTER_BACKEND=memory langgraph-ai-agent \
  --thread smoke-chat \
  -m "Say hello in one short sentence."
```

Or:

```bash
CHECKPOINTER_BACKEND=memory python - <<'PY'
from langchain_core.messages import HumanMessage
from langgraph_ai_agent.bootstrap import build_app
from langgraph_ai_agent.text import extract_text

app = build_app()
cfg = {"configurable": {"thread_id": "cli-plain"}}
result = app.agent.invoke(
    {"messages": [HumanMessage(content="Explain what you can do in 3 bullets.")]},
    config=cfg,
)
print(extract_text(result["messages"][-1].content))
PY
```

---

## 5. Stock tool (`get_stock_price`)

Needs `ALPHA_VANTAGE_API_KEY` and `TOOL_STOCK_ENABLED=true`.

```bash
CHECKPOINTER_BACKEND=memory langgraph-ai-agent \
  --thread smoke-stock \
  -m "What is the current stock price of AAPL? Use the stock tool."
```

Call the tool directly (no LLM):

```bash
python - <<'PY'
from langgraph_ai_agent.config import get_settings
from langgraph_ai_agent.tools.stock import build_stock_tool

tool = build_stock_tool(get_settings())
print(tool.invoke({"symbol": "AAPL"}))
PY
```

---

## 6. Web search (`TavilySearch`)

Needs `TAVILY_API_KEY` and `TOOL_SEARCH_ENABLED=true`.

```bash
CHECKPOINTER_BACKEND=memory langgraph-ai-agent \
  --thread smoke-search \
  -m "Search the web: top AI news headlines today. Use the search tool."
```

Direct tool:

```bash
python - <<'PY'
from langgraph_ai_agent.config import get_settings
from langgraph_ai_agent.tools.search import build_search_tool

tool = build_search_tool(get_settings())
print(tool.invoke({"query": "latest AI news"}))
PY
```

---

## 7. Purchase + HITL (`purchase_stock`)

Needs `TOOL_PURCHASE_ENABLED=true`. Use the **interactive** CLI (not `-m`).

```bash
CHECKPOINTER_BACKEND=memory langgraph-ai-agent --thread smoke-hitl
```

Then type:

```text
Buy 5 shares of AAPL.
```

You should see `HITL: Approve buying...` and a `yes` / `no` prompt.

`-m` will exit with an error if an interrupt is pending — that is expected.

---

## 8. RAG / PDF (`rag_tool`)

Needs `TOOL_RAG_ENABLED=true`, embeddings working, and a PDF on disk.

### Ingest + retrieve (service layer)

```bash
python - <<'PY'
from pathlib import Path
from langgraph_ai_agent.bootstrap import build_app

pdf = next(Path("data/uploads").glob("*.pdf"), None)
if pdf is None:
    raise SystemExit("Put a PDF under data/uploads/ first (or upload via Streamlit).")

app = build_app()
assert app.rag is not None
print(app.rag.ingest_document(pdf))
print(app.rag.retrieve("What is attention?")[:800])
PY
```

### Agent path (after ingest)

```bash
CHECKPOINTER_BACKEND=memory langgraph-ai-agent \
  --thread smoke-rag \
  -m "Using the indexed PDF, summarize the abstract in 3 bullets. Use rag_tool."
```

Streamlit is still the easiest way to **upload** a new PDF; CLI is best for re-testing ingest/retrieve.

---

## 9. Tool toggles

Disable a tool for isolation:

```bash
TOOL_SEARCH_ENABLED=false TOOL_PURCHASE_ENABLED=false \
  CHECKPOINTER_BACKEND=memory langgraph-ai-agent \
  -m "What is the stock price of MSFT? Use the stock tool."
```

---

## 10. Unit tests (no live APIs)

```bash
make test
# or focused:
pytest -q tests/test_chat_factory.py
pytest -q tests/test_embeddings_factory.py
pytest -q tests/test_vectorstore_factory.py
```

---

## Suggested sample prompts (agent `-m` / Streamlit)

| Module | Prompt |
|--------|--------|
| Plain chat | `Hello, reply in one short sentence.` |
| Stock | `What is the current stock price of AAPL? Use the stock tool.` |
| Search | `Search the web: who won the latest FIFA World Cup?` |
| Purchase / HITL | `Buy 5 shares of AAPL.` *(interactive CLI or Streamlit)* |
| RAG | `Summarize this document in 5 bullets.` *(after PDF ingest)* |
| Mixed | `What's AAPL's price, and also search for recent Apple news.` |

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---------|--------------|-----|
| `models/... is no longer available` | Retired Gemini model id | Update `LLM_MODEL` / `EMBEDDINGS_MODEL` in `.env` |
| `thought_signature` / tool 400 | Old `langchain-google-genai` | Need `>=4.3.7` (see `pyproject.toml` `[gemini]`) |
| Embedding / FAISS dim mismatch | Model change with old index | Delete `data/faiss/` (or chroma) and re-ingest |
| HITL error with `-m` | Non-interactive mode | Use REPL: `langgraph-ai-agent` with no `-m` |
| Streamlit stuck on old config | `@st.cache_resource` | Restart Streamlit after `.env` changes |
| Port already in use | Stale `streamlit` process | Kill listener on `8501` and `make run` again |

---

## Related docs

- [README.md](../README.md) — features, config table, architecture  
- [CONTRIBUTING.md](../CONTRIBUTING.md) — adding providers / backends  
- [`.env.example`](../.env.example) — env knobs and tool toggles  
