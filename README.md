# langgraph-ai-agent

Modular **LangGraph** agentic chatbot with swappable chat LLM, embeddings, checkpointer, and vector store — plus Streamlit UI, PDF RAG, tools, and human-in-the-loop (HITL).

## Features

- Factory-based providers: Gemini / OpenAI chat & embeddings
- Checkpointers: SQLite (default) / Memory
- Vector stores: FAISS (default) / Chroma
- Tools (env-toggleable): Tavily search, stock quote, PDF RAG, purchase HITL
- Streamlit UI: threads, streaming, PDF upload, Approve/Reject
- CLI smoke entrypoint with HITL

## Quick start

```bash
cd langgraph-ai-agent
python -m venv .venv
source .venv/bin/activate
make install          # gemini + rag + dev
cp .env.example .env  # fill API keys
make run              # streamlit
```

CLI smoke (memory checkpointer, no durable DB):

```bash
make smoke
# or: CHECKPOINTER_BACKEND=memory langgraph-ai-agent --thread demo
```

## Configuration

See [`.env.example`](.env.example). Important knobs:

| Variable | Default | Purpose |
|----------|---------|---------|
| `LLM_PROVIDER` / `LLM_MODEL` | `gemini` / `gemini-3.5-flash-lite` | Chat model |
| `EMBEDDINGS_PROVIDER` / `EMBEDDINGS_MODEL` | `gemini` / `gemini-embedding-001` | Embeddings |
| `CHECKPOINTER_BACKEND` | `sqlite` | `sqlite` or `memory` |
| `VECTOR_STORE_BACKEND` | `faiss` | `faiss` or `chroma` |
| `TOOL_*_ENABLED` | `true` | Enable/disable each tool |

**Index safety:** if you change embeddings provider/model or vector backend, wipe `data/faiss/` or `data/chroma/` and re-upload PDFs. A sidecar `index_meta.json` detects mismatches.

## Architecture

```text
Settings
  ├─ ChatModelFactory      → BaseChatModel
  ├─ EmbeddingsFactory     → Embeddings
  ├─ CheckpointerFactory   → SqliteSaver | MemorySaver
  └─ VectorStoreFactory    → FAISS | Chroma
        └─ RagService
              └─ ToolRegistry (respects TOOL_*_ENABLED)
                    └─ AgentGraphBuilder.compile()
```

Composition root: `langgraph_ai_agent.bootstrap.build_app()`.

## Adding a chat provider

1. Subclass `ChatModelProvider` in `src/langgraph_ai_agent/providers/chat/`.
2. Register in `ChatModelFactory._REGISTRY`.
3. Add optional extra in `pyproject.toml` if needed.
4. Document env vars; add a unit test.

Same pattern for embeddings, checkpointers, and vector stores — see [CONTRIBUTING.md](CONTRIBUTING.md).

## Development

```bash
make lint
make test
make smoke         # live CLI checks (chat + stock)
make install-all   # gemini + openai + rag + dev
```

CLI testing: short recipes in [CONTRIBUTING.md](CONTRIBUTING.md); full module guide in [docs/testing.md](docs/testing.md).

## License

Apache-2.0 — see [LICENSE](LICENSE).
