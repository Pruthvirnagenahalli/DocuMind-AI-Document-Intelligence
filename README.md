# DocuMind

Local-first **AI Document Intelligence System** built with FastAPI, PostgreSQL 19, SQLAlchemy 2.x, Alembic, ChromaDB, ONNX Runtime (`BAAI/bge-small-en-v1.5`), Ollama (`llama3.2:3b`), and React + Vite + TypeScript.

## Features

- **Document ingestion**: Upload PDF, DOCX (paragraphs + tables), and TXT (with encoding fallback) files up to 10 MB with magic-byte signature validation.
- **Page-aware chunking**: Extracts text page by page (skipping blank/scanned pages) and creates overlapping word-based chunks while preserving page numbers.
- **Relational persistence**: PostgreSQL 19 + SQLAlchemy 2.x ORM models (`documents`, `document_chunks`, `summaries`, `chat_sessions`, `chat_messages` with `JSONB` citations) managed via Alembic migrations.
- **Local semantic embeddings & vector search**: Direct ONNX Runtime inference of `BAAI/bge-small-en-v1.5` (384-dim, CLS pooling, L2 normalization, official retrieval query prefix) stored persistently in ChromaDB keyed by PostgreSQL chunk UUIDs.
- **Duplicate-free indexing & fail-safe deletion**: Reindexing deletes prior vectors per document before upserting. Upload indexing failures preserve PostgreSQL records (`status="indexing_failed"`) for retry via `/reindex`. Document deletion cleans ChromaDB first and returns `503` without deleting PostgreSQL rows if vector cleanup fails.
- **Grounded RAG Q&A & summarization**: Local Ollama (`llama3.2:3b`) answers strictly from retrieved sources with `[Source N]` citations and page references. A calibrated cosine similarity threshold (`RAG_MIN_SCORE=0.58`) short-circuits irrelevant queries with `insufficient_context=true`, `citations=[]`, and `used_llm=false` without calling Ollama.
- **Frontend UI**: React + Vite + TypeScript web interface featuring Document Library/Upload, Document Inspector & Summaries, Semantic Search, Grounded AI Chat with source citations, and live health indicators.

## Architecture

```text
React + Vite + TypeScript (frontend/, port 5173)
        |  (/api, /health proxy)
        v
FastAPI Backend (backend/app/, port 8000)
   ├── PyMuPDF + python-docx + text_chunker
   ├── PostgreSQL 19 + SQLAlchemy 2.x + Alembic  (source of truth)
   ├── ONNX Runtime (BAAI/bge-small-en-v1.5)     (data/models/hf_cache)
   ├── ChromaDB PersistentClient                 (data/chroma_db)
   └── Ollama REST API (llama3.2:3b)             (localhost:11434)
```

## Prerequisites

- Python **3.12+** (virtual environment in `.venv`)
- Node.js **20+** (`npm.cmd` on Windows PowerShell)
- **PostgreSQL 19** running locally with database `documind` owned by `documind_app`
- **Ollama** running locally with `llama3.2:3b` pulled:
  ```powershell
  ollama pull llama3.2:3b
  ```

## Setup

### 1. Environment variables

Copy `.env.example` to `.env` and set your PostgreSQL credentials (percent-encode special characters in the password, e.g. `@` → `%40`):

```powershell
Copy-Item .env.example .env
```

Key settings:
- `DATABASE_URL`: `postgresql+psycopg://documind_app:<PASSWORD>@localhost:5432/documind`
- `EMBEDDING_MODEL`: `BAAI/bge-small-en-v1.5`
- `MODEL_CACHE_DIR`: `data/models/hf_cache`
- `CHROMA_PERSIST_DIR`: `data/chroma_db`
- `OLLAMA_BASE_URL`: `http://localhost:11434`
- `OLLAMA_MODEL`: `llama3.2:3b`
- `RAG_MIN_SCORE`: `0.58` (cosine similarity threshold calibrated against `BAAI/bge-small-en-v1.5`)

### 2. Backend dependencies & database migration

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Apply migrations
$env:PATH = "C:\Program Files\PostgreSQL\19\bin;$env:PATH"
$env:PSYCOPG_IMPL = "python"
.\.venv\Scripts\python.exe -m alembic upgrade head
```

### 3. Frontend dependencies

```powershell
npm.cmd --prefix frontend install
```

## Running Locally

**Terminal 1 — FastAPI backend (`http://127.0.0.1:8000`)**

```powershell
$env:PATH = "C:\Program Files\PostgreSQL\19\bin;$env:PATH"
$env:PSYCOPG_IMPL = "python"
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload
```

**Terminal 2 — React + Vite frontend (`http://localhost:5173`)**

```powershell
npm.cmd --prefix frontend run dev
```

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Service welcome |
| `GET` | `/health` | Basic API liveness |
| `GET` | `/health/db` | PostgreSQL connectivity check |
| `GET` | `/health/vector` | ChromaDB status and vector count |
| `GET` | `/health/llm` | Ollama reachability and model availability |
| `POST` | `/api/documents/upload` | Upload, extract, chunk, persist, and index |
| `GET` | `/api/documents` | Paginated document list |
| `GET` | `/api/documents/{id}` | Document detail including extracted text |
| `GET` | `/api/documents/{id}/chunks` | Ordered chunks (optional `?page_number=`) |
| `POST` | `/api/documents/{id}/reindex` | Re-embed and replace vectors without duplicates |
| `POST` | `/api/documents/{id}/ask` | Document-scoped grounded RAG Q&A |
| `DELETE` | `/api/documents/{id}` | Fail-safe vector cleanup + cascade DB delete |
| `GET` | `/api/documents/{id}/summaries` | List document summaries |
| `POST` | `/api/documents/{id}/summaries` | Save a summary record |
| `POST` | `/api/documents/{id}/summarize` | Generate & save summary via Ollama |
| `DELETE` | `/api/documents/{id}/summaries/{summary_id}` | Delete a summary |
| `POST` | `/api/search` | Semantic search (optional `document_id`, `page_number`, `top_k`) |
| `POST` | `/api/chat/ask` | Grounded RAG Q&A (global or scoped, multi-turn history) |
| `POST` / `GET` / `DELETE` | `/api/chat/sessions*` | Chat session and message history CRUD |

## Testing & Verification

```powershell
# Backend test suite (isolated SQLite + ephemeral ChromaDB + mocked LLM)
.\.venv\Scripts\python.exe -m pytest -v

# Frontend typecheck & production build
npm.cmd --prefix frontend run build
```

## Windows Application Control Compatibility Notes

No OS security policies need to be modified to run DocuMind on Windows systems with Application Control enabled:

1. **`psycopg_binary` blocked**: Run Python/Alembic/Uvicorn with `PSYCOPG_IMPL=python` and `C:\Program Files\PostgreSQL\19\bin` on `PATH` to use PostgreSQL 19's official signed `libpq.dll`.
2. **`fastembed` / `mmh3` blocked**: `fastembed` eagerly imports `mmh3` (used only by sparse BM25/BM42 models). DocuMind runs the exact `BAAI/bge-small-en-v1.5` model directly via `onnxruntime` + `tokenizers` + `huggingface-hub`. `fastembed` remains documented as an optional alternative in `requirements.txt`.
3. **Rollup native `.node` addon blocked**: `frontend/package.json` uses `"overrides": { "rollup": "npm:@rollup/wasm-node@^4.0.0" }` so Vite builds cleanly via Rollup's official pure-WASM package.
4. **PowerShell script execution policy**: Invoke `npm.cmd` instead of `npm` if `npm.ps1` is blocked.

## Known Limitations

- The calibrated `RAG_MIN_SCORE=0.58` threshold rejects unrelated and weak-borderline questions, while lexically overlapping out-of-domain queries (e.g., *"gym membership cost"* against a library membership document) rely on the strict LLM grounding prompt.
- Terse questions omitting entity context (e.g., *"What is the contact email address?"* instead of *"library help desk email"*) may fall below `0.58`; adjust `RAG_MIN_SCORE` in `.env` if needed for your corpus.
- CPU-only inference of `llama3.2:3b` on 4-core mobile CPUs takes ~5–25 seconds per answer.
