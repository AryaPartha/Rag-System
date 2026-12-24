"""
services/rag_pipeline.py

Core RAG pipeline:
  1. Ingest  — PDF → clean text → chunks → embeddings → ChromaDB
  2. Query   — question → embedding → retrieve top-k → build prompt → LLM → answer
"""

import re
import logging
from pathlib import Path

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from django.conf import settings

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Singleton helpers — load heavy models once per process
# ---------------------------------------------------------------------------

from typing import Optional
_embedder = None
_chroma_client = None
_collection = None


def _get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        logger.info("Loading embedding model: %s", settings.EMBEDDING_MODEL)
        _embedder = SentenceTransformer(settings.EMBEDDING_MODEL)
    return _embedder


def _get_collection():
    global _chroma_client, _collection
    if _collection is None:
        Path(settings.CHROMA_DIR).mkdir(parents=True, exist_ok=True)
        _chroma_client = chromadb.PersistentClient(
            path=settings.CHROMA_DIR,
            settings=Settings(anonymized_telemetry=False),
        )
        _collection = _chroma_client.get_or_create_collection(
            name="documents",
            metadata={"hnsw:space": "cosine"},
        )
        logger.info("ChromaDB collection ready. Count: %d", _collection.count())
    return _collection


# ---------------------------------------------------------------------------
# Step 1 — Text extraction
# ---------------------------------------------------------------------------

def extract_text_from_pdf(file_path: str) -> str:
    """Extract raw text from a PDF file using pypdf."""
    from pypdf import PdfReader

    reader = PdfReader(file_path)
    pages = []
    for page in reader.pages:
        text = page.extract_text() or ""
        pages.append(text)
    return "\n".join(pages)


# ---------------------------------------------------------------------------
# Step 2 — Cleaning
# ---------------------------------------------------------------------------

def clean_text(raw: str) -> str:
    """Normalise whitespace, remove junk characters."""
    # Collapse multiple blank lines
    text = re.sub(r"\n{3,}", "\n\n", raw)
    # Remove non-printable characters except newlines/tabs
    text = re.sub(r"[^\x09\x0A\x20-\x7E\u00A0-\uFFFF]", " ", text)
    # Normalise spaces
    text = re.sub(r" {2,}", " ", text)
    return text.strip()


# ---------------------------------------------------------------------------
# Step 3 — Chunking
# ---------------------------------------------------------------------------

def chunk_text(text: str, chunk_size: int | None = None) -> list[str]:
    """
    Split text into overlapping chunks of ~chunk_size characters,
    breaking at sentence boundaries where possible.
    """
    size = chunk_size or settings.CHUNK_SIZE
    overlap = size // 5        # 20% overlap keeps context across boundaries

    # Split on sentence-ending punctuation
    sentences = re.split(r"(?<=[.!?])\s+", text)

    chunks: list[str] = []
    current = ""

    for sentence in sentences:
        if len(current) + len(sentence) + 1 <= size:
            current = (current + " " + sentence).strip()
        else:
            if current:
                chunks.append(current)
            # Start new chunk with overlap from previous
            overlap_text = current[-overlap:] if len(current) > overlap else current
            current = (overlap_text + " " + sentence).strip()

    if current:
        chunks.append(current)

    return [c for c in chunks if len(c) > 20]   # drop tiny fragments


# ---------------------------------------------------------------------------
# Step 4 — Embed & store in ChromaDB
# ---------------------------------------------------------------------------

def ingest_text(doc_id: int, title: str, text: str, chunk_size: int | None = None) -> int:
    """
    Clean, chunk, embed and store already-extracted text.
    Returns the number of chunks stored. Shared by PDF ingestion and the
    evaluation harness (which ingests plain-text corpus files).
    """
    clean = clean_text(text)
    chunks = chunk_text(clean, chunk_size=chunk_size)

    logger.info("  %d chunks created", len(chunks))

    embedder = _get_embedder()
    collection = _get_collection()

    # Remove any existing chunks for this document (re-ingestion support)
    try:
        existing = collection.get(where={"doc_id": doc_id})
        if existing["ids"]:
            collection.delete(ids=existing["ids"])
            logger.info("  Removed %d old chunks", len(existing["ids"]))
    except Exception:
        pass

    if not chunks:
        return 0

    # Build unique IDs
    ids = [f"doc{doc_id}_chunk{i}" for i in range(len(chunks))]
    metadatas = [{"doc_id": doc_id, "title": title, "chunk_index": i} for i in range(len(chunks))]

    # Embed in one batch
    vectors = embedder.encode(chunks, show_progress_bar=False).tolist()

    collection.add(documents=chunks, embeddings=vectors, ids=ids, metadatas=metadatas)
    logger.info("  Stored %d chunks in ChromaDB", len(chunks))

    return len(chunks)


def ingest_records(
    doc_id: int,
    title: str,
    records: list[dict],
    batch_size: int = 256,
) -> int:
    """
    Embed and store pre-formatted records in ChromaDB in batches.
    Each record is {"text": str, "metadata": dict}.
    Removes any old chunks for doc_id first (re-ingestion support).
    """
    embedder = _get_embedder()
    collection = _get_collection()

    try:
        existing = collection.get(where={"doc_id": doc_id})
        if existing["ids"]:
            collection.delete(ids=existing["ids"])
            logger.info("  Removed %d old chunks", len(existing["ids"]))
    except Exception:
        pass

    if not records:
        return 0

    stored = 0
    for start in range(0, len(records), batch_size):
        batch = records[start:start + batch_size]
        texts = [r["text"] for r in batch]
        ids = [f"doc{doc_id}_chunk{start + i}" for i in range(len(batch))]
        metadatas = []
        for i, r in enumerate(batch):
            meta = {"doc_id": doc_id, "title": title, "chunk_index": start + i}
            extra = r.get("metadata") or {}
            for k, v in extra.items():
                if v is not None:
                    meta[k] = v
            metadatas.append(meta)

        vectors = embedder.encode(texts, show_progress_bar=False).tolist()
        collection.add(documents=texts, embeddings=vectors, ids=ids, metadatas=metadatas)
        stored += len(batch)

    logger.info("  Stored %d chunks/rows in ChromaDB", stored)
    return stored


def ingest_document(doc_id: int, title: str, file_path: str) -> int:
    """
    Full ingestion pipeline for one PDF document.
    Returns the number of chunks stored.
    """
    logger.info("Ingesting document %d: %s", doc_id, title)
    raw = extract_text_from_pdf(file_path)
    return ingest_text(doc_id, title, raw)


def _format_row_text(sheet_name: str, row_number: int, col_names: list[str], values: tuple) -> str:
    parts = [f"Sheet: {sheet_name}", f"row: {row_number}"]
    for name, val in zip(col_names, values):
        if val is None or (isinstance(val, str) and val == ""):
            continue
        parts.append(f"{name}: {val}")
    return " | ".join(parts)


def ingest_tabular_document(doc_id: int, title: str, file_path: str) -> dict:
    """
    Parse a CSV/XLSX file, persist all sheets into SQLite, and embed up to
    settings.MAX_EMBED_ROWS rows in ChromaDB in batches.
    Cleans up partial Chroma vectors and the SQLite file on any failure.
    """
    from services.table_store import delete_table_db, save_workbook_to_sqlite
    from services.tabular_parser import parse_tabular_file

    max_embed_rows = int(getattr(settings, "MAX_EMBED_ROWS", 5000))
    logger.info("Ingesting tabular document %d: %s", doc_id, title)

    workbook = parse_tabular_file(file_path, doc_id=doc_id)
    db_path = save_workbook_to_sqlite(workbook, doc_id=doc_id)

    try:
        records: list[dict] = []
        for sheet in workbook.sheets:
            if len(records) >= max_embed_rows:
                break
            col_names = [c["name"] for c in sheet.columns]
            remaining = max_embed_rows - len(records)
            if sheet.row_count == 0 or remaining <= 0:
                continue
            col_lists = [sheet.df[name].tolist() for name in col_names]
            for row_idx, raw_row in enumerate(zip(*col_lists), start=1):
                if row_idx > remaining:
                    break
                text = _format_row_text(sheet.sheet_name, row_idx, col_names, raw_row)
                records.append({
                    "text": text,
                    "metadata": {
                        "doc_type": "table",
                        "sheet": sheet.sheet_name,
                        "row_number": row_idx,
                    },
                })

        chunk_count = ingest_records(doc_id, title, records)
    except Exception:
        delete_document_chunks(doc_id)
        delete_table_db(doc_id, db_path=db_path)
        raise

    embedding_truncated = workbook.total_rows > chunk_count
    schema_summary = {
        "sheets": [s.schema for s in workbook.sheets],
        "total_rows": workbook.total_rows,
        "embedded_rows": chunk_count,
        "embedding_truncated": embedding_truncated,
    }
    return {
        "table_db_path": str(db_path),
        "row_count": workbook.total_rows,
        "chunk_count": chunk_count,
        "embedded_rows": chunk_count,
        "embedding_truncated": embedding_truncated,
        "schema_summary": schema_summary,
    }


def delete_document_chunks(doc_id: int) -> None:
    """Remove all ChromaDB entries for a document."""
    collection = _get_collection()
    try:
        existing = collection.get(where={"doc_id": doc_id})
        if existing["ids"]:
            collection.delete(ids=existing["ids"])
    except Exception as exc:
        logger.warning("Could not delete chunks for doc %d: %s", doc_id, exc)


# ---------------------------------------------------------------------------
# Step 5 — Query pipeline
# ---------------------------------------------------------------------------

def retrieve_chunks(question: str, top_k: int | None = None, where: dict | None = None) -> list[dict]:
    """
    Embed the question and retrieve the most relevant chunks.
    Returns a list of dicts: {text, title, doc_id, score}
    """
    k = top_k or settings.TOP_K
    embedder = _get_embedder()
    collection = _get_collection()

    if collection.count() == 0:
        return []

    q_vector = embedder.encode([question], show_progress_bar=False).tolist()
    query_kwargs = {"query_embeddings": q_vector, "n_results": min(k, collection.count())}
    if where:
        query_kwargs["where"] = where
    results = collection.query(**query_kwargs)

    chunks = []
    for i, doc in enumerate(results["documents"][0]):
        meta = results["metadatas"][0][i]
        distance = results["distances"][0][i]
        chunks.append({
            "text": doc,
            "title": meta.get("title", "Unknown"),
            "doc_id": meta.get("doc_id"),
            "score": round(1 - distance, 3),   # cosine similarity
        })
    return chunks


def build_prompt(question: str, chunks: list[dict]) -> str:
    """Construct the RAG prompt from retrieved context chunks."""
    context_parts = []
    for i, chunk in enumerate(chunks, 1):
        context_parts.append(f"[Source {i}: {chunk['title']}]\n{chunk['text']}")

    context = "\n\n---\n\n".join(context_parts)

    return f"""You are a helpful assistant that answers questions based on the provided documents.
Use ONLY the information from the context below. If the answer is not in the context, say so clearly.

CONTEXT:
{context}

QUESTION: {question}

ANSWER:"""


def call_llm(prompt: str) -> str:
    """Send the prompt to the configured LLM and return the answer text."""
    provider = settings.LLM_PROVIDER.lower()

    if provider == "groq":
        from groq import Groq
        client = Groq(api_key=settings.GROQ_API_KEY)
        response = client.chat.completions.create(
            model=settings.GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1024,
            temperature=0.2,
        )
        return response.choices[0].message.content.strip()

    elif provider == "openai":
        from openai import OpenAI
        client = OpenAI(api_key=settings.OPENAI_API_KEY)
        response = client.chat.completions.create(
            model=settings.OPENAI_MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1024,
            temperature=0.2,
        )
        return response.choices[0].message.content.strip()

    else:
        raise ValueError(f"Unknown LLM provider: {provider!r}. Use 'groq' or 'openai'.")


def answer_question(question: str) -> dict:
    """
    Full RAG query pipeline.

    Returns:
        {
            "answer": str,
            "sources": [{"title": str, "text": str, "score": float}, ...]
        }
    """
    chunks = retrieve_chunks(question)

    if not chunks:
        return {
            "answer": "No documents have been uploaded yet. Please upload a PDF first.",
            "sources": [],
        }

    prompt = build_prompt(question, chunks)
    answer = call_llm(prompt)

    sources = [{"title": c["title"], "text": c["text"][:300], "score": c["score"]} for c in chunks]

    return {"answer": answer, "sources": sources}
