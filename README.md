# RAG System — Ask questions about your PDFs

A Django web application that lets you upload PDF documents and chat with them using AI.

**Stack:** Django · ChromaDB · sentence-transformers · Groq (or OpenAI) · Docker

---

## Quick start (local)

### 1. Clone & create a virtual environment

```bash
git clone <your-repo>
cd ragproject
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment

```bash
cp .env.example .env
```

Open `.env` and set at minimum:

| Variable | What to put |
|---|---|
| `DJANGO_SECRET_KEY` | Any long random string |
| `LLM_PROVIDER` | `groq` (free) or `openai` |
| `GROQ_API_KEY` | From https://console.groq.com (free) |
| `OPENAI_API_KEY` | From https://platform.openai.com (paid) |

### 4. Initialise the database

```bash
python manage.py migrate
python manage.py createsuperuser   # optional, for /admin
```

### 5. Run

```bash
python manage.py runserver
```

Open http://localhost:8000 — upload a PDF, then go to /chat/ and start asking questions.

---

## Run with Docker

```bash
cp .env.example .env   # fill in your API keys
docker compose up --build
```

The app will be available at http://localhost:8000.

Data (uploaded PDFs, ChromaDB index, SQLite) is persisted in local volumes.

---

## How it works

```
Upload PDF
    │
    ▼
Extract text (pypdf)
    │
    ▼
Clean & chunk (~500 chars, 20% overlap)
    │
    ▼
Embed chunks (sentence-transformers: all-MiniLM-L6-v2)
    │
    ▼
Store in ChromaDB (local persistent vector store)
    │
    ▼
User asks a question
    │
    ▼
Embed question → cosine similarity search → top-3 chunks
    │
    ▼
Build prompt: [context chunks] + [question]
    │
    ▼
LLM (Groq llama3 or OpenAI GPT) generates answer
    │
    ▼
Return answer + source citations to user
```

---

## Project structure

```
ragproject/
├── config/              Django project settings & URLs
│   ├── settings.py
│   ├── urls.py
│   └── wsgi.py
├── ragapp/              Main Django app
│   ├── models.py        Document, ChatSession, ChatMessage
│   ├── views.py         Upload, delete, chat, ask (AJAX)
│   ├── urls.py
│   ├── admin.py
│   └── templates/
│       └── ragapp/
│           ├── base.html
│           ├── index.html   Document management UI
│           └── chat.html    Chat UI
├── services/
│   └── rag_pipeline.py  Core RAG logic (ingest + query)
├── manage.py
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── .env.example
```

---

## Configuration

All tunable parameters live in `.env`:

| Variable | Default | Notes |
|---|---|---|
| `LLM_PROVIDER` | `groq` | `groq` or `openai` |
| `GROQ_MODEL` | `llama3-8b-8192` | Fast & free |
| `OPENAI_MODEL` | `gpt-3.5-turbo` | |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Local, no API needed |
| `CHUNK_SIZE` | `500` | Characters per chunk |
| `TOP_K` | `3` | Chunks retrieved per query |

---

## API endpoints

| Method | URL | Description |
|---|---|---|
| GET | `/` | Document list & upload form |
| POST | `/upload/` | Upload & ingest a PDF |
| POST | `/delete/<id>/` | Remove a document |
| GET | `/status/<id>/` | Polling — JSON status of ingestion |
| GET | `/chat/` | Chat UI |
| POST | `/ask/` | AJAX — `{question}` → `{answer, sources}` |
| POST | `/chat/clear/` | Clear current session |

---

## Getting a free Groq API key

1. Go to https://console.groq.com
2. Sign up (free)
3. Create an API key
4. Paste it into `.env` as `GROQ_API_KEY`

Groq runs Llama 3 at ~500 tokens/second — very fast, and the free tier is generous.

---

## Extending the project

- **Multiple file types** — swap `pypdf` for `unstructured` to handle Word docs, HTML, etc.
- **Better chunking** — use LangChain's `RecursiveCharacterTextSplitter` for smarter splits
- **Re-ranking** — add a cross-encoder after retrieval for higher precision
- **Streaming responses** — use Server-Sent Events with the Groq/OpenAI streaming API
- **Authentication** — add `django-allauth` for user accounts
- **Production DB** — swap SQLite for PostgreSQL in `settings.py`
