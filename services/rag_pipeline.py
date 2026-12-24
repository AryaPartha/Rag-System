"""
services/rag_pipeline.py

Core RAG pipeline:
  1. Ingest  — PDF → clean text → chunks → embeddings → ChromaDB
  2. Query   — question → embedding → retrieve top-k → build prompt → LLM → answer
"""

import datetime as dt
import math
import re
import logging
from collections import Counter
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
    """Extract raw text from a PDF file using pypdf layout mode to preserve spacing."""
    from pypdf import PdfReader

    reader = PdfReader(file_path)
    pages = []
    for page in reader.pages:
        try:
            text = page.extract_text(extraction_mode="layout") or ""
        except TypeError:
            text = page.extract_text() or ""
        if not text.strip():
            text = page.extract_text() or ""
        # Collapse wide layout padding per line while preserving line breaks.
        cleaned_lines = [re.sub(r"[ \t]{2,}", " ", line).strip() for line in text.splitlines()]
        pages.append("\n".join(cleaned_lines))
    return "\n\n".join(pages)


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

_SECTION_HEADING_RE = re.compile(
    r"^(?:[A-Z][A-Z0-9 &/\-]{1,39})$"
)
_KNOWN_HEADINGS = {
    "education", "experience", "work experience", "professional experience",
    "skills", "technical skills", "projects", "certifications", "summary",
    "objective", "achievements", "awards", "publications", "languages",
    "contact", "profile", "internships", "internship", "coursework",
}
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")


def _is_section_heading(line: str) -> bool:
    stripped = line.strip().rstrip(":").strip()
    if not stripped or len(stripped) > 45:
        return False
    if stripped.lower() in _KNOWN_HEADINGS:
        return True
    if _SECTION_HEADING_RE.match(stripped) and any(c.isalpha() for c in stripped):
        # Avoid treating single short abbreviations or dates as headings
        return len(stripped) >= 4
    return False


def chunk_by_sections(text: str, chunk_size: int | None = None) -> list[dict]:
    """
    Split text into chunks grouped by detected section headings (e.g. EDUCATION,
    EXPERIENCE), keeping the heading inside every chunk of that section.
    Falls back to chunk_text() when no section headings are detected.
    Returns list of {"text": str, "section": str | None}.
    """
    size = chunk_size or settings.CHUNK_SIZE
    lines = text.splitlines()

    sections: list[tuple[str | None, list[str]]] = []
    current_heading: str | None = None
    current_lines: list[str] = []
    found_heading = False

    for line in lines:
        if _is_section_heading(line):
            if current_lines and any(l.strip() for l in current_lines):
                sections.append((current_heading, current_lines))
            current_heading = line.strip().rstrip(":").strip()
            current_lines = []
            found_heading = True
        else:
            current_lines.append(line)

    if current_lines and any(l.strip() for l in current_lines):
        sections.append((current_heading, current_lines))

    if not found_heading:
        return [{"text": c, "section": None} for c in chunk_text(text, chunk_size=size)]

    result: list[dict] = []
    for heading, body_lines in sections:
        body = "\n".join(l for l in body_lines if l.strip()).strip()
        if not body:
            continue
        if heading:
            prefix = f"{heading}\n"
            budget = max(120, size - len(prefix))
            if len(body) <= budget:
                result.append({"text": f"{prefix}{body}", "section": heading})
            else:
                for sub in chunk_text(body, chunk_size=budget):
                    result.append({"text": f"{prefix}{sub}", "section": heading})
        else:
            for sub in chunk_text(body, chunk_size=size):
                result.append({"text": sub, "section": None})

    return result


def ingest_text(doc_id: int, title: str, text: str, chunk_size: int | None = None, section_aware: bool = False) -> int:
    """
    Clean, chunk, embed and store already-extracted text.
    Returns the number of chunks stored. Shared by PDF ingestion and the
    evaluation harness (which ingests plain-text corpus files).
    """
    clean = clean_text(text)
    if section_aware:
        chunk_items = chunk_by_sections(clean, chunk_size=chunk_size)
    else:
        chunk_items = [{"text": c, "section": None} for c in chunk_text(clean, chunk_size=chunk_size)]

    chunks = [item["text"] for item in chunk_items]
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
    metadatas = []
    for i, item in enumerate(chunk_items):
        meta = {"doc_id": doc_id, "title": title, "chunk_index": i}
        if item["section"]:
            meta["section"] = item["section"]
        metadatas.append(meta)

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
    Uses layout-aware extraction and section-aware chunking.
    Returns the number of chunks stored.
    """
    logger.info("Ingesting document %d: %s", doc_id, title)
    raw = extract_text_from_pdf(file_path)
    return ingest_text(doc_id, title, raw, section_aware=True)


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


def _bm25_scores(query: str, documents: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
    """Pure-Python Okapi BM25 scores for a list of chunk texts."""
    if not documents:
        return []
    q_tokens = _TOKEN_RE.findall(query.lower())
    if not q_tokens:
        return [0.0] * len(documents)

    tokenized = [_TOKEN_RE.findall(d.lower()) for d in documents]
    n_docs = len(tokenized)
    avgdl = (sum(len(t) for t in tokenized) / n_docs) or 1.0

    df: Counter[str] = Counter()
    for tokens in tokenized:
        for tok in set(tokens):
            df[tok] += 1

    scores: list[float] = []
    for tokens in tokenized:
        tf = Counter(tokens)
        dl = len(tokens)
        s = 0.0
        for tok in q_tokens:
            freq = tf.get(tok, 0)
            if freq == 0:
                continue
            doc_freq = df.get(tok, 0)
            idf = math.log((n_docs - doc_freq + 0.5) / (doc_freq + 0.5) + 1.0)
            denom = freq + k1 * (1.0 - b + b * dl / avgdl)
            s += idf * (freq * (k1 + 1.0) / denom)
        scores.append(s)
    return scores


def retrieve_hybrid_chunks(question: str, top_k: int = 5, where: dict | None = None) -> list[dict]:
    """
    Combine BM25 keyword search with Chroma vector search using Reciprocal
    Rank Fusion (RRF), returning the top_k chunks.
    """
    collection = _get_collection()
    total = collection.count()
    if total == 0:
        return []

    get_kwargs: dict = {"include": ["documents", "metadatas"]}
    if where:
        get_kwargs["where"] = where
    all_data = collection.get(**get_kwargs)
    ids = all_data["ids"]
    docs = all_data["documents"]
    metas = all_data["metadatas"]
    if not ids:
        return []

    # Vector search across a candidate pool (or entire small collection).
    pool_k = min(max(top_k * 4, 20), len(ids))
    embedder = _get_embedder()
    q_vector = embedder.encode([question], show_progress_bar=False).tolist()
    q_kwargs: dict = {"query_embeddings": q_vector, "n_results": pool_k}
    if where:
        q_kwargs["where"] = where
    vec_res = collection.query(**q_kwargs)

    vec_rank: dict[str, int] = {}
    vec_score: dict[str, float] = {}
    for rank, cid in enumerate(vec_res["ids"][0], start=1):
        vec_rank[cid] = rank
        vec_score[cid] = round(1 - vec_res["distances"][0][rank - 1], 3)

    # BM25 keyword search over all candidate chunks.
    bm25 = _bm25_scores(question, docs)
    bm25_order = sorted(range(len(ids)), key=lambda idx: bm25[idx], reverse=True)
    bm25_rank = {ids[idx]: rank for rank, idx in enumerate(bm25_order, start=1) if bm25[idx] > 0}

    # Reciprocal Rank Fusion.
    rrf_k = 60.0
    fused = []
    for idx, cid in enumerate(ids):
        score = 0.0
        if cid in vec_rank:
            score += 1.0 / (rrf_k + vec_rank[cid])
        if cid in bm25_rank:
            score += 1.0 / (rrf_k + bm25_rank[cid])
        meta = metas[idx] or {}
        fused.append((score, idx, {
            "text": docs[idx],
            "title": meta.get("title", "Unknown"),
            "doc_id": meta.get("doc_id"),
            "section": meta.get("section"),
            "score": round(vec_score.get(cid, 0.0), 3),
        }))

    fused.sort(key=lambda item: item[0], reverse=True)
    return [item[2] for item in fused[:top_k]]


def _get_full_text_chunks_if_small(max_chars: int | None = None, where: dict | None = None) -> list[dict] | None:
    """
    If all matching indexed chunks total <= max_chars (default 8000), return them
    grouped and ordered by document so the LLM sees the entire document without loss.
    Otherwise return None.
    """
    threshold = int(getattr(settings, "FULL_TEXT_THRESHOLD_CHARS", 8000)) if max_chars is None else max_chars
    collection = _get_collection()
    if collection.count() == 0:
        return []

    get_kwargs: dict = {"include": ["documents", "metadatas"]}
    if where:
        get_kwargs["where"] = where
    all_data = collection.get(**get_kwargs)
    docs = all_data["documents"]
    metas = all_data["metadatas"]
    if not docs:
        return []

    total_chars = sum(len(d) for d in docs)
    if total_chars > threshold:
        return None

    items = []
    for text, meta in zip(docs, metas):
        meta = meta or {}
        items.append((meta.get("doc_id") or 0, meta.get("chunk_index") or 0, {
            "text": text,
            "title": meta.get("title", "Unknown"),
            "doc_id": meta.get("doc_id"),
            "section": meta.get("section"),
            "score": 1.0,
        }))
    items.sort(key=lambda x: (x[0], x[1]))

    # Group chunks per document so the prompt presents one contiguous document block.
    grouped: list[dict] = []
    cur_doc = None
    cur_title = None
    cur_parts: list[str] = []
    for doc_id, _, chunk in items:
        if cur_doc is None or doc_id != cur_doc:
            if cur_parts:
                grouped.append({"text": "\n\n".join(cur_parts), "title": cur_title, "doc_id": cur_doc, "score": 1.0})
            cur_doc = doc_id
            cur_title = chunk["title"]
            cur_parts = [chunk["text"]]
        else:
            cur_parts.append(chunk["text"])
    if cur_parts:
        grouped.append({"text": "\n\n".join(cur_parts), "title": cur_title, "doc_id": cur_doc, "score": 1.0})
    return grouped


def build_prompt(question: str, chunks: list[dict], today: dt.date | None = None) -> str:
    """Construct the RAG prompt from retrieved context chunks, including today's date."""
    current_date = (today or dt.date.today()).isoformat()
    context_parts = []
    for i, chunk in enumerate(chunks, 1):
        context_parts.append(f"[Source {i}: {chunk['title']}]\n{chunk['text']}")

    context = "\n\n---\n\n".join(context_parts)

    return f"""You are a helpful assistant that answers questions based on the provided documents.
Today's date is {current_date}. Use it when calculating durations involving "Present" or "Current".
Use ONLY the information from the context below. If the answer is not in the context, say so clearly.
Keep answers concise and direct. Use Markdown tables only when presenting tabular data.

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


def _get_ready_tabular_docs() -> list[dict]:
    """Fetch ready CSV/XLSX documents with SQLite table paths."""
    try:
        from ragapp.models import Document
        qs = Document.objects.filter(
            status=Document.STATUS_READY,
            file_type__in=[Document.FILE_TYPE_CSV, Document.FILE_TYPE_XLSX],
        ).exclude(table_db_path="")
        return [
            {
                "id": d.id,
                "title": d.title,
                "file_type": d.file_type,
                "table_db_path": d.table_db_path,
                "row_count": d.row_count,
                "schema_summary": d.schema_summary or {},
            }
            for d in qs
        ]
    except Exception:
        return []


def answer_question(question: str, llm_fn=None, doc_id: int | None = None) -> dict:
    """
    Full RAG query pipeline.

    When doc_id is specified, routing, retrieval (including the full-text path),
    and SQL execution are restricted strictly to that document.

    Returns:
        {
            "answer": str,
            "sources": [{"title": str, "text": str, "score": float}, ...],
            "route": "sql" | "lookup" | "clarify",
            "method_label": "SQL" | "Search" | "Clarify",
            "files": list[str],
            "query_used": str,
            "truncated": bool,
            "table_result": dict | None,
        }
    """
    from services.router import explain_sql_result, generate_and_run_sql, route_question

    llm = llm_fn or call_llm
    all_tabular = _get_ready_tabular_docs()
    where_filter: dict | None = None

    if doc_id is not None:
        where_filter = {"doc_id": doc_id}
        tabular_docs = [d for d in all_tabular if d["id"] == doc_id]
    else:
        tabular_docs = all_tabular

    decision = route_question(question, tabular_docs, llm, allow_clarify=(doc_id is None))

    if decision["route"] == "clarify":
        candidates = decision.get("candidates") or [d["title"] for d in tabular_docs]
        file_list = ", ".join(f"**{name}**" for name in candidates)
        return {
            "answer": f"Multiple documents could answer that question: {file_list}. Please select a specific document from the dropdown and ask again.",
            "sources": [],
            "route": "clarify",
            "method_label": "Clarify",
            "files": candidates,
            "query_used": "",
            "truncated": False,
            "table_result": None,
        }

    if decision["route"] == "sql" and decision["doc_id"] is not None:
        target = next((d for d in tabular_docs if d["id"] == decision["doc_id"]), None)
        if target is not None:
            sql_res = generate_and_run_sql(question, target, llm)
            answer = explain_sql_result(question, target["title"], sql_res, llm)
            if sql_res.truncated and "truncat" not in answer.lower():
                answer += f"\n\n*(Note: results truncated to the first {sql_res.row_count} rows.)*"
            table_payload = {
                "columns": sql_res.columns,
                "rows": sql_res.rows,
                "row_count": sql_res.row_count,
                "truncated": sql_res.truncated,
            }
            sources = [{
                "title": target["title"],
                "text": f"SQL returned {sql_res.row_count} row(s)"
                + (" (truncated)" if sql_res.truncated else ""),
                "score": 1.0,
            }]
            return {
                "answer": answer,
                "sources": sources,
                "route": "sql",
                "method_label": "SQL",
                "files": [target["title"]],
                "query_used": sql_res.sql,
                "truncated": sql_res.truncated,
                "table_result": table_payload,
            }

    full_chunks = _get_full_text_chunks_if_small(where=where_filter)
    if full_chunks is not None:
        chunks = full_chunks
    else:
        chunks = retrieve_hybrid_chunks(question, top_k=5, where=where_filter)

    if not chunks:
        msg = (
            "No indexed content was found for the selected document."
            if doc_id is not None
            else "No documents have been uploaded yet. Please upload a PDF, CSV, or XLSX first."
        )
        return {
            "answer": msg,
            "sources": [],
            "route": "lookup",
            "method_label": "Search",
            "files": [],
            "query_used": "",
            "truncated": False,
            "table_result": None,
        }

    prompt = build_prompt(question, chunks)
    answer = llm(prompt)

    sources = [{"title": c["title"], "text": c["text"][:300], "score": c["score"]} for c in chunks]
    file_names = list(dict.fromkeys(c["title"] for c in chunks))

    return {
        "answer": answer,
        "sources": sources,
        "route": "lookup",
        "method_label": "Search",
        "files": file_names,
        "query_used": "",
        "truncated": False,
        "table_result": None,
    }
