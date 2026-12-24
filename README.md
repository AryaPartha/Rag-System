# RAG System — Ask questions about your PDFs, CSVs, and Excel files

A Django web application that lets you upload PDF, CSV, and Excel (`.xlsx`) documents and ask questions about them using AI.

**Stack:** Django 4.2 · SQLite · ChromaDB · sentence-transformers (`all-MiniLM-L6-v2`) · Groq (`openai/gpt-oss-20b` default) or OpenAI · LangGraph · MCP · Docker

---

## Quick start (local)

### 1. Create a virtual environment & install dependencies

```bash
python -m venv venv
venv\Scripts\activate            # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
```

Set at minimum in `.env`:

| Variable | Default | Notes |
|---|---|---|
| `DJANGO_SECRET_KEY` | `dev-secret-key-change-in-production` | Use a long random string in production |
| `LLM_PROVIDER` | `groq` | `groq` or `openai` |
| `GROQ_API_KEY` | *(empty)* | From https://console.groq.com |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | Configurable Groq model |
| `OPENAI_API_KEY` | *(empty)* | Only needed when `LLM_PROVIDER=openai` |
| `OPENAI_MODEL` | `gpt-3.5-turbo` | Configurable OpenAI model |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Local, no embedding API key needed |
| `CHUNK_SIZE` | `500` | Characters per text chunk |
| `TOP_K` | `3` | Default chunks retrieved by `retrieve_chunks()` |
| `MAX_UPLOAD_MB` | `10` | Server-side upload size limit |
| `MAX_TABLE_ROWS` | `50000` | Max rows parsed/stored in SQLite per file |
| `MAX_EMBED_ROWS` | `5000` | Max table rows embedded in ChromaDB (all rows stay in SQLite) |
| `MAX_TABLE_SHEETS` | `20` | Max sheets per `.xlsx` workbook |
| `MAX_ZIP_UNCOMPRESSED_MB` | `50` | Zip-bomb safety limit for `.xlsx` |
| `SQL_TIMEOUT_SEC` | `2` | Read-only SQLite query timeout |
| `SQL_MAX_ROWS` | `200` | Row cap for SQL query results (`truncated=True` when hit) |
| `STALE_PROCESSING_MINUTES` | `15` | Timeout after which stuck `processing` jobs are marked `error` |

### 3. Initialise the database & run

```bash
python manage.py migrate
python manage.py runserver
```

Open http://127.0.0.1:8000 to upload `.pdf`, `.csv`, or `.xlsx` files (`.xls` is not supported), then go to `/chat/` to ask questions.

---

## Run with Docker

```bash
cp .env.example .env   # fill in your API keys
docker compose up --build
```

Runs a single Gunicorn web container serving Django on port `8000`, persisting `./media` (uploads and per-document SQLite table DBs), `./chroma_db`, and `./db.sqlite3`.

---

## How it works

- **Database:** SQLite (`db.sqlite3`) for app metadata (`Document`, `ChatSession`, `ChatMessage`).
- **Background ingestion:** Daemon `threading.Thread` per upload (`ragapp/views.py`), polling `/status/<id>/` every 2s. Stale `processing` jobs older than `STALE_PROCESSING_MINUTES` are automatically marked `error`. Partial ingestion failures clean up ChromaDB vectors and the document's `.sqlite` file.
- **PDF path:**
  1. Server validates extension (`.pdf`), size, and `%PDF-` magic bytes.
  2. Extracts text with `pypdf>=7.0` (`extraction_mode="layout"`) and preserves line breaks.
  3. Chunks by detected section headings (`EDUCATION`, `EXPERIENCE`, etc.), keeping each heading inside every chunk of that section (`chunk_by_sections()`).
  4. Embeds with `all-MiniLM-L6-v2` into ChromaDB (`chroma_db/`).
- **CSV / XLSX path:**
  1. Server validates extension (`.csv`, `.xlsx`), size, magic bytes (`PK\x03\x04` for `.xlsx`), zip uncompressed size, sheet count, and row count.
  2. Parses with `services/tabular_parser.py` without modifying cell values: leading-zero IDs (e.g. `00123`) stay strings, negative numbers stay numeric, `"NA"`/`"None"`/`"NULL"` stay verbatim text, unambiguous dates use ISO `YYYY-MM-DD`, ambiguous slash dates (e.g. `03/04/2026`) are left unparsed.
  3. Saves all sheets (up to `MAX_TABLE_ROWS`) into a per-document SQLite file (`media/tables/doc_<id>.sqlite`) with sanitized, double-quoted identifiers.
  4. Embeds up to `MAX_EMBED_ROWS` rows in batches into ChromaDB with `doc_type="table"`, `sheet`, and `row_number` metadata. The UI displays a notice when rows are truncated from embedding.
- **Query routing (`services/router.py`):**
  - Routes each question to **`sql`** or **`lookup`** (no `mixed` route).
  - **`sql`:** Sends only the schema and up to 3 sample values per column to the LLM, prohibits unrequested filters, runs the SQL via `execute_readonly_sql()` (read-only URI `?mode=ro`, `PRAGMA query_only=ON`, strict `sqlite3.set_authorizer` allowlist, `SQLITE_LIMIT_LENGTH` 1 MB, `SQLITE_LIMIT_SQL_LENGTH` 16 KB, timeout, row cap, 1 repair retry), and explains only the returned rows while stating any filter applied and flagging truncation. Cell values are treated strictly as untrusted data.
  - **`lookup`:** If the indexed corpus is `<= 8,000` characters (`FULL_TEXT_THRESHOLD_CHARS`), sends the full ordered document text directly to the LLM; otherwise runs hybrid BM25 + Chroma vector search with Reciprocal Rank Fusion (top 5). Prompts include today's date for duration questions.
- **Chat UI (`ragapp/templates/ragapp/chat.html`):** Renders assistant Markdown (including saved history) sanitized with `DOMPurify` (with `textContent` fallback), keeps source text and SQL queries as `textContent`, and shows a collapsible **SQL query** toggle for SQL answers.

---

## Project structure

```text
├── config/                 Django settings & URLs (SQLite)
├── ragapp/                 Models (Document, ChatSession, ChatMessage), views, templates
├── services/
│   ├── rag_pipeline.py     PDF/tabular ingestion, batched ChromaDB, hybrid BM25+vector, LLM calls
│   ├── tabular_parser.py   CSV & XLSX parser, limits, schema summaries
│   ├── table_store.py      Per-document SQLite store & read-only sandboxed executor
│   └── router.py           Question router ("sql" | "lookup"), SQL generation/retry, explanation
├── mcp_server/
│   ├── server.py           MCP stdio server (search_documents, list_tables, query_table)
│   └── tools.py            Tool logic, shared-secret auth, retries, structured errors
├── agent/
│   └── graph.py            LangGraph retrieve -> answer -> check loop with bounded retry
├── evaluation/             Sample corpus (txt, csv, xlsx), golden datasets, eval runner
├── tests/                  pytest suite (unit, sandbox, upload, PDF retrieval, M5, MCP, golden)
├── .github/workflows/ci.yml
├── requirements.txt
└── requirements-dev.txt
```

---

## API endpoints

| Method | URL | Description |
|---|---|---|
| GET | `/` | Document list & upload form |
| POST | `/upload/` | Upload & ingest a `.pdf`, `.csv`, or `.xlsx` |
| POST | `/delete/<id>/` | Remove file, ChromaDB vectors, and `.sqlite` table DB |
| GET | `/status/<id>/` | JSON status (`status`, `file_type`, `chunk_count`, `row_count`, `embedded_rows`, `embedding_truncated`, `error_message`) |
| GET | `/chat/` | Chat UI |
| POST | `/ask/` | JSON `{question}` → `{answer, sources, route, query_used, truncated, table_result}` |
| POST | `/chat/clear/` | Clear current chat session |

---

## Testing & evaluation

```bash
pip install -r requirements-dev.txt
MCP_API_KEY=test pytest -q     # PowerShell: $env:MCP_API_KEY="test"; pytest -q
```

All tests run without real LLM API calls (CI uses `RAG_EMBEDDER=real` for retrieval regression and mocks all LLM calls).

```bash
python -m evaluation.run_eval --chunk-sizes 300,500,800
```

---

## MCP tool server

```bash
MCP_API_KEY=your-secret python -m mcp_server.server    # stdio transport
```

| Tool | Inputs | Description |
|---|---|---|
| `search_documents` | `query` (1–1000 chars), `top_k` (1–10, default 3), `api_key` | Cosine search over ChromaDB chunks |
| `list_tables` | `api_key` | Lists ready CSV/XLSX documents and schema summaries (no file paths) |
| `query_table` | `doc_id` (positive int), `sql`, `api_key` | Resolves DB path server-side and runs `execute_readonly_sql()` |

All tools return `{"ok": true, ...}` or `{"ok": false, "error": {"code", "message", "retryable"}}`.
Error codes: `unauthorized`, `server_misconfigured`, `invalid_argument`, `not_found`, `invalid_query`, `retrieval_unavailable`, `internal_error`.

---

## LangGraph agent

`agent/graph.py` implements a single `retrieve → answer → check` LangGraph workflow with a lexical grounding heuristic and one bounded retry (`top_k + 2`). `make_tool_retriever()` connects it to `mcp_server.tools.search_documents`.
