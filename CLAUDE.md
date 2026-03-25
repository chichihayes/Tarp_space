# CLAUDE.md — TarpSpace Phase 1 Backend

## Project Overview

TarpSpace is a semantic mandate-matching engine. It connects people based on what they need and offer using sentence embeddings for fast vector retrieval and an LLM for intelligent validation.

## Tech Stack

| Layer | Technology |
|---|---|
| API framework | FastAPI 0.115.5 |
| Server | Uvicorn 0.32.1 |
| Embeddings | sentence-transformers (BAAI/bge-large-en-v1.5, ~1.3GB) |
| Vector ops | NumPy (in-memory cosine similarity) |
| LLM validation | Google Gemini 2.5 Flash via OpenRouter |
| Database | SQLite (`tarpspace.db`, auto-created on first run) |
| Data validation | Pydantic 2.x |

## Repository Structure

```
Tarp_space_test/
├── CLAUDE.md               # This file
├── README.md               # User-facing documentation
├── requirements.txt        # Python dependencies
├── .env                    # API key (never commit real keys)
├── test_match.py           # CLI entry point for testing
├── api/
│   ├── __init__.py
│   └── api.py              # FastAPI app, routes, startup logic
├── Core/
│   ├── __init__.py
│   └── matcher.py          # EmbeddingStore + TarpSpaceMatcher classes
└── Data/
    ├── __init__.py
    └── agent.py            # 70 seed agents (embedded as AGENTS list)
```

## Key Modules

### `Core/matcher.py`
- **`EmbeddingStore`** — Builds a NumPy embedding index from all agent mandates; exposes `search(query, top_k)` returning cosine-similarity ranked results.
- **`TarpSpaceMatcher`** — Orchestrates the full pipeline: `init_db()` → `seed_agents()` → `search()` → optional `validate_with_llm()` → log to SQLite.

### `api/api.py`
- Instantiates `TarpSpaceMatcher` at startup (triggers model download + DB seed on first run).
- Endpoints: `POST /match`, `GET /agents`, `GET /agents/{id}`, `GET /logs`, `GET /health`.
- CORS enabled for all origins.

### `Data/agent.py`
- 70 agents across 5 categories: Tech & Work, Learning, Business & Money, Creative, Lifestyle.
- IDs: `AGT-001` through `AGT-070`.

## Database

- **Type:** SQLite, file `tarpspace.db` in the project root (auto-created).
- **Tables:** `agents`, `match_logs`.
- **No migrations** — schema created via raw SQL in `init_db()`.
- Seeding runs automatically if the `agents` table is empty.

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `OPENROUTER_API_KEY` | Optional | Enables LLM validation step. Without it, only vector results are returned. Get a free key at openrouter.ai. |

Store the key in `.env` at the project root or export it in your shell. The `.env` file is not committed.

## Running the App

### CLI (quickest for testing)

```bash
python test_match.py "I need a React developer for a fintech project"
python test_match.py --demo          # runs 8 predefined queries
python test_match.py "query" --json  # raw JSON output
python test_match.py "query" --top-k 10
```

### API Server

```bash
uvicorn api.api:app --reload --port 8000
```

Swagger UI: http://localhost:8000/docs

> **Note:** The README contains a typo — the correct module path is `api.api:app`, not `api.app:app`.

## Match Pipeline

```
POST /match  →  embed query (BAAI/bge-large-en-v1.5)
             →  cosine similarity search → top-K agents
             →  [optional] Gemini LLM validate + reason
             →  ranked results with scores + explanations
             →  log to SQLite
```

## Development Notes

- First run downloads the embedding model (~1.3GB) and caches it via HuggingFace cache.
- The model path is `BAAI/bge-large-en-v1.5`. Cache location: `~/.cache/huggingface/` (Linux/Mac) or `%USERPROFILE%\.cache\huggingface\` (Windows).
- `tarpspace.db` is ephemeral — safe to delete; it will be recreated and reseeded on next startup.
- Python 3.9+ recommended. NumPy 1.26.x requires Python < 3.13.

## Phase 2 Roadmap

- Pinecone for scalable vector storage (swap `EmbeddingStore`)
- Real user accounts + mandate storage
- Agent negotiation loop (LLM asks clarifying questions)
- `POST /agents` to register agents dynamically
- Match request / connection flow (accept/decline)
- Webhook or notification on match found
