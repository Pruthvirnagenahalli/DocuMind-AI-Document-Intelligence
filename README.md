# DocuMind — AI-Powered Document Intelligence System

[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-19-4169E1?logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![React](https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.7-3178C6?logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![Vite](https://img.shields.io/badge/Vite-6-646CFF?logo=vite&logoColor=white)](https://vite.dev/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Store-FF6B35)](https://www.trychroma.com/)
[![Ollama](https://img.shields.io/badge/Ollama-llama3.2%3A3b-000000)](https://ollama.com/)

**DocuMind** is a local-first, full-stack Retrieval-Augmented Generation (RAG) platform for uploading, indexing, searching, summarizing, and conversing with your private documents—without sending document content to external cloud APIs.

Organizations and individuals regularly need accurate answers from dense PDFs, Word documents, and text files. Standard keyword search misses semantic meaning, while generic LLM chat risks hallucinating facts without verifiable sources. DocuMind solves this by pairing **PostgreSQL 19** as the relational source of truth, **local ONNX Runtime embeddings** (`BAAI/bge-small-en-v1.5`) stored in **ChromaDB**, and **local Ollama inference** (`llama3.2:3b`) with strict citation grounding, calibrated insufficient-context short-circuiting, and real-time **NDJSON streaming**.

---

## Key Features

- **Document Ingestion (PDF, DOCX, TXT)**: Validates file extensions, enforces size limits (default 10 MB), checks magic-byte signatures, detects encoding fallback for plain text, and computes SHA-256 content hashes.
- **Page-Aware Text Extraction & Chunking**: Extracts PDF content page by page (skipping blank/empty pages), reads DOCX paragraphs and tables, and splits text into overlapping word-based chunks while preserving page metadata.
- **Local ONNX Embeddings**: Runs `BAAI/bge-small-en-v1.5` (384-dimensional vectors) directly through ONNX Runtime with CLS pooling, L2 normalization, and the official BGE retrieval query prefix—no external embedding API required.
- **ChromaDB Semantic Search**: Stores chunk vectors persistently on disk keyed by PostgreSQL chunk UUIDs, supporting global, document-scoped, and page-scoped similarity search hydrated from PostgreSQL.
- **PostgreSQL Persistence**: Manages `documents`, `document_chunks`, `summaries`, `chat_sessions`, and `chat_messages` (with `JSONB` citations) via SQLAlchemy 2.x and Alembic migrations, with deterministic chronological chat ordering.
- **Grounded RAG Question Answering**: Orchestrates multi-turn conversation history, vector retrieval, PostgreSQL verification, and local Ollama inference using a persistent pooled HTTP client.
- **Source Citations & Insufficient-Context Protection**: Attaches verified `[Source N]` citations with filename, page number, chunk reference, and similarity score. A calibrated cosine similarity threshold (`RAG_MIN_SCORE=0.58`) rejects weak/unrelated queries with `insufficient_context=true`, `citations=[]`, and `used_llm=false` without calling Ollama.
- **AI Document Summaries**: Generates and persists `brief`, `detailed`, or `bullet_points` summaries grounded strictly in the document's extracted text.
- **Streaming AI Chat & Summaries**: Real-time NDJSON streaming endpoints powered by FastAPI `StreamingResponse` and Ollama's streaming API, with incremental UI rendering, a **Stop Generation** control (`AbortController`), client-disconnect cleanup, and non-persistence of cancelled or failed partial outputs.
- **Document Management & Health Monitoring**: Includes duplicate-free vector reindexing (`/reindex`), fail-safe deletion (deletes ChromaDB vectors first and returns `503` while preserving PostgreSQL records if cleanup fails), and live health endpoints for API, PostgreSQL, ChromaDB, and Ollama.

---

## Technology Stack

| Layer | Technologies |
|---|---|
| **Frontend** | React 18, TypeScript 5.7, Vite 6 (`@rollup/wasm-node` override for Windows App Control compatibility), modern CSS |
| **Backend** | Python 3.12+, FastAPI, Uvicorn, Pydantic v2, `pydantic-settings`, `httpx`, `anyio`, PyMuPDF (`pymupdf`), `python-docx`, `charset-normalizer` |
| **Database** | PostgreSQL 19, SQLAlchemy 2.x ORM, `psycopg` 3, Alembic migrations |
| **AI / ML** | ONNX Runtime (`BAAI/bge-small-en-v1.5`), Hugging Face `tokenizers` & `huggingface-hub`, NumPy, ChromaDB (persistent local store), Ollama (`llama3.2:3b`) |
| **Developer Tools** | Pytest (isolated SQLite, ephemeral ChromaDB, mocked LLM), `reportlab` (PDF test generation), Git, npm / TypeScript (`tsc --noEmit`) |

---

## System Architecture

```mermaid
flowchart LR
    User["User (Browser)"] --> UI["React + Vite + TypeScript\n(port 5173)"]
    UI -->|"/api, /health proxy"| API["FastAPI Backend\n(port 8000)"]

    subgraph Processing["Document & Retrieval Pipeline"]
        direction TB
        Ingest["Extraction & Chunking\n(PyMuPDF / python-docx)"]
        Embed["ONNX Runtime Embeddings\n(BAAI/bge-small-en-v1.5)"]
        RAG["RAG Orchestrator\n(threshold, grounding, NDJSON)"]
    end

    API --> Ingest
    API --> RAG
    Ingest --> Embed

    API --> PG[("PostgreSQL 19\n(Source of Truth)")]
    Embed --> Chroma[("ChromaDB\n(Persistent Vectors)")]
    RAG --> Embed
    RAG --> Chroma
    RAG --> PG
    RAG -->|"Pooled HTTP\n(127.0.0.1:11434)"| Ollama["Ollama Local LLM\n(llama3.2:3b)"]
```

---

## Core Workflows

### 1. Document Ingestion Workflow
1. Client uploads a `.pdf`, `.docx`, or `.txt` file to `POST /api/documents/upload`.
2. Backend validates extension, size (≤ `MAX_FILE_SIZE_MB`), non-empty body, and magic bytes (`%PDF-`, `PK\x03\x04`, or non-binary TXT).
3. Extraction and page-aware chunking run in a worker thread (`anyio.to_thread.run_sync`), producing text pages and overlapping chunks (`CHUNK_SIZE=500`, `CHUNK_OVERLAP=50` words).
4. `Document` and `DocumentChunk` records are committed to **PostgreSQL** (`status="processed"`).
5. Chunks are embedded locally with `BAAI/bge-small-en-v1.5` and upserted into **ChromaDB** using PostgreSQL chunk UUIDs as deterministic vector IDs.
6. Document status updates to `"indexed"`. If vector indexing fails, PostgreSQL records are preserved with `status="indexing_failed"` and can be retried via `POST /api/documents/{id}/reindex`.

### 2. RAG Question-Answering Workflow (Standard & Streaming)
1. Client sends a question (optional `session_id`, `document_id`, `page_number`, `top_k`) to `POST /api/chat/ask` (or `/ask/stream`, or document-scoped equivalents).
2. Backend validates scope, loads recent session history (up to `RAG_MAX_HISTORY_MESSAGES`), embeds the query with the BGE retrieval prefix, and searches **ChromaDB** (without redundant collection counts or duplicate text fetches).
3. Matching chunk IDs are hydrated and verified against **PostgreSQL**, keeping only chunks meeting `RAG_MIN_SCORE` (`0.58`) within `RAG_MAX_CONTEXT_CHARS` (`8000`).
4. **Insufficient-context short-circuit**: If zero chunks survive filtering, DocuMind returns a clear refusal with `insufficient_context=true`, `citations=[]`, and `used_llm=false`—Ollama is **not** called.
5. **Grounded generation**: Otherwise, the backend builds a strict context-grounded prompt and calls **Ollama** (`http://127.0.0.1:11434`) via a persistent pooled `httpx.Client` with `OLLAMA_KEEP_ALIVE=15m`, `OLLAMA_NUM_CTX=2048`, and `OLLAMA_RAG_NUM_PREDICT=256`.
6. For `/ask/stream`, FastAPI emits NDJSON events (`meta` → `token`* → `done` or `error`). Citations in `meta`/`done` come strictly from the verified PostgreSQL-hydrated retrieval set.
7. User and assistant messages are persisted with monotonically ordered UTC timestamps **only after complete generation**; disconnects, cancellations, empty responses, and stream errors leave no partial assistant message in PostgreSQL.

---

## Project Structure

```text
DocuMind/
├── backend/
│   ├── alembic/                 # Alembic environment & schema migration (0001_initial_schema)
│   ├── app/
│   │   ├── api/                 # Routers: documents, summaries, search, chat, streaming helpers
│   │   ├── core/                # Pydantic Settings config & logging setup
│   │   ├── database/            # SQLAlchemy 2.x Base, engine, session & health check
│   │   ├── models/              # ORM models: Document, DocumentChunk, Summary, ChatSession, ChatMessage
│   │   ├── schemas/             # Pydantic request/response contracts
│   │   ├── services/            # Reader, chunker, processor, ONNX embeddings, ChromaDB, Ollama, RAG
│   │   └── main.py              # FastAPI app, lifespan cleanup, CORS & health endpoints
│   └── tests/                   # 70 pytest tests (unit, persistence, search, RAG, ordering, streaming)
├── frontend/
│   └── src/
│       ├── api/client.ts        # Typed REST & NDJSON streaming client
│       ├── components/          # HealthBar, DocumentsView, InspectorView, SearchView, ChatView
│       ├── types/api.ts         # TypeScript API & stream event interfaces
│       └── App.tsx              # Application shell & navigation
├── .env.example                 # Environment variable template (no real secrets)
├── alembic.ini                  # Alembic configuration
├── pyproject.toml               # Pytest configuration
├── requirements.txt             # Backend Python dependencies
└── sample.{pdf,docx,txt}        # Sample input documents
```

---

## Installation & Setup (Windows PowerShell)

### Prerequisites
- **Python 3.12+** (with virtual environment at `.venv`)
- **Node.js 20+** (use `npm.cmd` in Windows PowerShell if `npm.ps1` is blocked)
- **PostgreSQL 19** installed and running locally
- **Ollama** installed and running locally

### 1. Clone the repository
```powershell
git clone https://github.com/Pruthvirnagenahalli/DocuMind-AI-Document-Intelligence.git
Set-Location DocuMind-AI-Document-Intelligence
```

### 2. Create a Python virtual environment & install backend dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. Install frontend dependencies
```powershell
npm.cmd --prefix frontend install
```

### 4. Configure environment variables
Copy `.env.example` to `.env` and fill in your PostgreSQL password (percent-encode special characters, e.g., `@` → `%40`):
```powershell
Copy-Item .env.example .env
```

Never commit `.env` to Git (it is already listed in `.gitignore`).

### 5. Set up PostgreSQL & apply migrations
Ensure a PostgreSQL 19 database (default name `documind`) and application role (default `documind_app`) exist and match `DATABASE_URL` in `.env`, then run Alembic migrations:
```powershell
$env:PATH = "C:\Program Files\PostgreSQL\19\bin;$env:PATH"
$env:PSYCOPG_IMPL = "python"
.\.venv\Scripts\python.exe -m alembic upgrade head
```

Verify the current revision:
```powershell
.\.venv\Scripts\python.exe -m alembic current
```

### 6. Set up Ollama & pull the LLM model
Install Ollama for Windows from [ollama.com](https://ollama.com/), ensure the service is running on `127.0.0.1:11434`, and pull `llama3.2:3b`:
```powershell
ollama pull llama3.2:3b
ollama list
```

> **Note:** On the first document upload or search, DocuMind automatically downloads and caches the `BAAI/bge-small-en-v1.5` ONNX model and tokenizer under `data/models/hf_cache` (gitignored).

---

## Environment Variables (`.env.example`)

| Variable | Default | Description |
|---|---|---|
| `APP_NAME` | `DocuMind API` | FastAPI application title |
| `APP_VERSION` | `1.0.0` | Application version |
| `ENVIRONMENT` | `development` | Runtime environment label |
| `DEBUG` | `true` | Debug mode toggle |
| `LOG_LEVEL` | `INFO` | Application log level |
| `CORS_ORIGINS` | `["http://localhost:5173","http://127.0.0.1:5173"]` | Allowed frontend origins (JSON list) |
| `MAX_FILE_SIZE_MB` | `10` | Maximum uploaded file size (MB) |
| `CHUNK_SIZE` | `500` | Target words per chunk |
| `CHUNK_OVERLAP` | `50` | Overlapping words between adjacent chunks |
| `DATABASE_URL` | *(commented placeholder)* | PostgreSQL URL: `postgresql+psycopg://<USER>:<PASSWORD>@localhost:5432/documind` |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Hugging Face ONNX embedding model repository |
| `EMBEDDING_ONNX_FILE` | `onnx/model.onnx` | ONNX model artifact path inside repo |
| `EMBEDDING_BATCH_SIZE` | `32` | Batch size for document chunk embeddings |
| `MODEL_CACHE_DIR` | `data/models/hf_cache` | Local directory for cached ONNX/tokenizer files |
| `CHROMA_PERSIST_DIR` | `data/chroma_db` | Persistent ChromaDB storage directory |
| `CHROMA_COLLECTION_NAME` | `documind_chunks` | ChromaDB collection name |
| `DEFAULT_SEARCH_TOP_K` | `5` | Default semantic search result count |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Ollama API base URL (IPv4 avoids Windows `localhost` IPv6 fallback delay) |
| `OLLAMA_MODEL` | `llama3.2:3b` | Ollama model tag used for RAG & summaries |
| `OLLAMA_TIMEOUT_SECONDS` | `120` | Request/stream timeout for Ollama inference (seconds) |
| `OLLAMA_NUM_CTX` | `2048` | Ollama context window size (`num_ctx`) |
| `OLLAMA_TEMPERATURE` | `0.1` | Sampling temperature for grounded answers/summaries |
| `OLLAMA_KEEP_ALIVE` | `15m` | Duration Ollama keeps the model warm in memory (`keep_alive`) |
| `OLLAMA_RAG_NUM_PREDICT` | `256` | Maximum output tokens (`num_predict`) for RAG answers |
| `OLLAMA_SUMMARY_NUM_PREDICT` | `384` | Maximum output tokens (`num_predict`) for document summaries |
| `RAG_TOP_K` | `5` | Default retrieved chunks per RAG query |
| `RAG_MAX_CONTEXT_CHARS` | `8000` | Maximum context characters sent to RAG prompt |
| `RAG_MAX_HISTORY_MESSAGES` | `6` | Maximum prior session messages included as chat history |
| `RAG_MIN_SCORE` | `0.58` | Minimum cosine similarity threshold to accept retrieved chunks |
| `SUMMARY_MAX_CONTEXT_CHARS` | `6000` | Maximum document characters sent to summary prompt |

---

## Running Locally

Open two Windows PowerShell terminals from the project root.

**Terminal 1 — FastAPI Backend (`http://127.0.0.1:8000`)**
```powershell
$env:PATH = "C:\Program Files\PostgreSQL\19\bin;$env:PATH"
$env:PSYCOPG_IMPL = "python"
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload
```
Interactive OpenAPI docs are available at `http://127.0.0.1:8000/docs`.

**Terminal 2 — React + Vite Frontend (`http://localhost:5173`)**
```powershell
npm.cmd --prefix frontend run dev
```
The Vite dev server proxies `/api` and `/health` requests to `http://127.0.0.1:8000`.

---

## API Endpoint Reference

### System & Health
| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Welcome status response |
| `GET` | `/health` | Basic API liveness check |
| `GET` | `/health/db` | PostgreSQL connectivity check (`503` if unreachable) |
| `GET` | `/health/vector` | ChromaDB connectivity and vector count (`503` if unreachable) |
| `GET` | `/health/llm` | Ollama reachability and model availability (`503` if unavailable) |

### Documents & Document-Scoped RAG
| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/documents/upload` | Upload PDF/DOCX/TXT, persist to PostgreSQL, and index in ChromaDB |
| `GET` | `/api/documents` | Paginated document list (`skip`, `limit`; defers `extracted_text`) |
| `GET` | `/api/documents/{id}` | Document details including `extracted_text` |
| `GET` | `/api/documents/{id}/chunks` | Ordered chunks (optional `?page_number=`) |
| `POST` | `/api/documents/{id}/reindex` | Re-embed and replace ChromaDB vectors from PostgreSQL chunks |
| `POST` | `/api/documents/{id}/ask` | Document-scoped grounded RAG Q&A |
| `POST` | `/api/documents/{id}/ask/stream` | Document-scoped streaming grounded RAG Q&A (`application/x-ndjson`) |
| `DELETE` | `/api/documents/{id}` | Fail-safe ChromaDB cleanup + cascade PostgreSQL delete |

### Summaries
| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/documents/{id}/summaries` | List persisted summaries for a document |
| `POST` | `/api/documents/{id}/summaries` | Save a summary record |
| `POST` | `/api/documents/{id}/summarize` | Generate (`brief` \| `detailed` \| `bullet_points`) & persist summary via Ollama |
| `POST` | `/api/documents/{id}/summarize/stream` | Stream summary as NDJSON and persist only upon full completion |
| `DELETE` | `/api/documents/{id}/summaries/{summary_id}` | Delete a persisted summary |

### Search & Chat
| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/search` | Semantic search (optional `document_id`, `page_number`, `top_k`) |
| `POST` | `/api/chat/ask` | Grounded RAG Q&A (global or scoped, multi-turn history) |
| `POST` | `/api/chat/ask/stream` | Streaming grounded RAG Q&A (`application/x-ndjson`) |
| `POST` | `/api/chat/sessions` | Create a chat session (optional `document_id`, `title`) |
| `GET` | `/api/chat/sessions` | List chat sessions (optional `document_id`, `skip`, `limit`) |
| `GET` | `/api/chat/sessions/{session_id}` | Retrieve a single chat session |
| `DELETE` | `/api/chat/sessions/{session_id}` | Delete a chat session and cascade-delete its messages |
| `GET` | `/api/chat/sessions/{session_id}/messages` | List messages in deterministic chronological order |
| `POST` | `/api/chat/sessions/{session_id}/messages` | Persist a chat message inside a session |

### NDJSON Streaming Event Format
All three streaming endpoints return `Content-Type: application/x-ndjson` with `Cache-Control: no-cache` and `X-Accel-Buffering: no`:
- **`POST /api/chat/ask/stream`** & **`POST /api/documents/{id}/ask/stream`**:
  - `{"type": "meta", "citations": [...], "used_llm": true|false, "insufficient_context": true|false, "model_name": "..."}`
  - `{"type": "token", "content": "..."}` (emitted incrementally)
  - `{"type": "done", ...AskResponse}` (emitted only after complete generation and DB persistence)
  - `{"type": "error", "code": "...", "detail": "..."}` (on LLM/timeout/stream error; partial output is not persisted)
- **`POST /api/documents/{id}/summarize/stream`**:
  - `{"type": "meta", "document_id": "...", "summary_type": "...", "model_name": "..."}`
  - `{"type": "token", "content": "..."}`
  - `{"type": "done", "summary": {...SummaryResponse}}` (persisted only on completion)
  - `{"type": "error", "code": "...", "detail": "..."}`

---

## Testing & Verification

```powershell
# Run full backend pytest suite (isolated SQLite + ephemeral ChromaDB + mocked LLM)
.\.venv\Scripts\python.exe -m pytest -v

# Type-check frontend only
npm.cmd --prefix frontend run typecheck

# Type-check and build frontend production bundle
npm.cmd --prefix frontend run build
```

### Verified Latest Results
- **Backend (`pytest`)**: `70 passed in 12.12s` (0 warnings) — covers extraction, chunking, ORM models, persistence APIs, semantic search, ONNX embeddings, ChromaDB vector store, RAG grounding & relevance threshold, deterministic chat ordering, LLM service errors, and NDJSON streaming/cancellation.
- **Frontend (`tsc --noEmit && vite build`)**: Passed in `2.79s` (`dist/index.html` 0.42 kB, `dist/assets/index-zAdg3PJ_.css` 9.39 kB, `dist/assets/index-BcjYO3r5.js` 177.98 kB).

---

## Performance Observations

Performance depends heavily on CPU cores, available RAM, GPU acceleration, prompt length, and whether Ollama's model and KV cache are warm. **No hardware-independent speed is guaranteed.**

Two metrics matter most for interactive RAG:
- **Time to First Token (TTFT)**: Latency until the user sees the first generated token. Streaming dramatically reduces perceived wait time once retrieval and prompt evaluation finish.
- **Total Generation Time**: Wall-clock duration until the full answer or summary finishes generating. Streaming does not eliminate total CPU/GPU compute time, though warm KV-cache reuse and `127.0.0.1` pooling substantially reduce overhead.

Observed local measurements on a single CPU-only 4-core Windows laptop (`Intel Core i5-10310U`, 16 GB RAM, `llama3.2:3b`, 3-page PDF / 3 chunks):

| Workload | Mode | Observed TTFT | Observed Total Time | Notes |
|---|---|---|---|---|
| `GET /health/llm` | `localhost` → `127.0.0.1` | — | ~2,428–3,180 ms → ~432 ms | Eliminated Windows IPv6 fallback delay |
| Warm RAG (`POST /api/chat/ask`) | Non-streaming (Stage 1) | 3,174.03 ms | 3,174.03 ms | Down from 5,741.67 ms pre-optimization |
| RAG (`POST /api/chat/ask`) | Non-streaming (cold prefix) | 15,559.23 ms | 15,559.23 ms | 80 chars output |
| RAG (`POST /api/chat/ask/stream`) | Streaming (warm KV cache) | **193.59 ms** | 3,395.17 ms | 20 tokens / 80 chars |
| Summary (`POST /api/documents/{id}/summarize`) | Non-streaming (cold prefix) | 19,737.07 ms | 19,737.07 ms | 540 chars output |
| Summary (`POST /api/documents/{id}/summarize/stream`) | Streaming (warm KV cache) | **208.03 ms** | 18,720.08 ms | 107 tokens / 524 chars |

Additional optimizations already active:
- Persistent pooled `httpx.Client` closed cleanly on FastAPI shutdown.
- `OLLAMA_KEEP_ALIVE=15m` prevents reloading `llama3.2:3b` between turns.
- `defer(Document.extracted_text)` in document list queries avoids loading full document text unnecessarily.
- ChromaDB similarity search skips redundant `collection.count()` calls and document text reads (PostgreSQL hydrates authoritative text).
- Frontend debounces page-filter chunk requests and avoids duplicate document/message fetches after uploads and chat turns.

---

## Windows Application Control Compatibility Notes

No OS security policies need to be modified to run DocuMind on Windows systems with Application Control enabled:

1. **`psycopg_binary` blocked**: Run Python/Alembic/Uvicorn with `PSYCOPG_IMPL=python` and `C:\Program Files\PostgreSQL\19\bin` on `PATH` to use PostgreSQL 19's signed `libpq.dll`.
2. **`fastembed` / `mmh3` blocked**: `fastembed` eagerly imports `mmh3` (used only by sparse BM25/BM42 models). DocuMind runs `BAAI/bge-small-en-v1.5` directly via `onnxruntime` + `tokenizers` + `huggingface-hub`. `fastembed` remains documented as an optional alternative in `requirements.txt`.
3. **Rollup native `.node` addon blocked**: `frontend/package.json` configures `"overrides": { "rollup": "npm:@rollup/wasm-node@^4.0.0" }` so Vite builds cleanly with Rollup's official pure-WASM package.
4. **PowerShell script execution policy**: Invoke `npm.cmd` instead of `npm` when `npm.ps1` is blocked.

---

## Known Limitations

- **Local-only / single-user scope**: There is no user authentication, authorization, or multi-tenant isolation implemented yet.
- **No OCR support**: Scanned or image-only PDFs without embedded text yield empty pages and are rejected with HTTP `422`.
- **Relevance threshold trade-offs**: `RAG_MIN_SCORE=0.58` was calibrated against `BAAI/bge-small-en-v1.5` on sample documents. Lexically overlapping out-of-domain queries rely on the strict grounding prompt, while very terse queries omitting entity context may fall below `0.58`. Tune `RAG_MIN_SCORE` in `.env` for your corpus.
- **Summary context truncation**: Documents longer than `SUMMARY_MAX_CONTEXT_CHARS` (`6000` chars by default) are truncated before summarization rather than summarized with a multi-pass map-reduce pipeline.
- **CPU inference latency**: On CPU-only laptops, total generation time for longer summaries remains several seconds even though streaming keeps TTFT low.

---

## Future Improvements

- Optional user authentication and per-user document/chat isolation.
- OCR pipeline for scanned PDFs and image-based documents.
- Map-reduce / hierarchical summarization for long documents beyond `SUMMARY_MAX_CONTEXT_CHARS`.
- Hybrid retrieval combining BM25 keyword scoring with dense vector similarity and optional reranking.
- Configurable model selector in the UI and automatic GPU acceleration notes.
- Containerized local setup (`docker-compose`) for one-command PostgreSQL, backend, and frontend startup.
- Exportable chat transcripts and summaries (Markdown/PDF).

---

## License

No license has been added to this repository yet. All rights remain reserved by the author until a license file is explicitly added.
