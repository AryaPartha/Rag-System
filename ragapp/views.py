"""
ragapp/views.py

Three views:
  - index          GET  /            — home + upload form
  - upload_document POST /upload/    — ingest a PDF
  - delete_document POST /delete/<id>/
  - chat           GET  /chat/       — chat UI
  - ask            POST /ask/        — AJAX endpoint, returns JSON
"""

import datetime as dt
import json
import logging
import threading
from pathlib import Path

from django.conf import settings
from django.http import JsonResponse
from django.shortcuts import render, redirect, get_object_or_404
from django.utils import timezone
from django.views.decorators.http import require_POST, require_GET

from .models import Document, ChatSession, ChatMessage

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {".pdf": Document.FILE_TYPE_PDF, ".csv": Document.FILE_TYPE_CSV, ".xlsx": Document.FILE_TYPE_XLSX}


def _mark_stale_processing_documents() -> int:
    """Mark documents stuck in 'processing' past STALE_PROCESSING_MINUTES as error."""
    minutes = int(getattr(settings, "STALE_PROCESSING_MINUTES", 15))
    cutoff = timezone.now() - dt.timedelta(minutes=minutes)
    return Document.objects.filter(
        status=Document.STATUS_PROCESSING,
        uploaded_at__lt=cutoff,
    ).update(
        status=Document.STATUS_ERROR,
        error_message=f"Processing timed out after {minutes} minutes. Please delete and re-upload.",
    )


def _validate_uploaded_file(uploaded_file) -> tuple[str | None, str | None]:
    """
    Validate file extension, size, and magic bytes on the server.
    Returns (file_type, error_message).
    """
    ext = Path(uploaded_file.name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        return None, "Only PDF, CSV, and XLSX files are supported."

    max_mb = float(getattr(settings, "MAX_UPLOAD_MB", 10))
    max_bytes = int(max_mb * 1024 * 1024)
    if uploaded_file.size == 0:
        return None, "Uploaded file is empty."
    if uploaded_file.size > max_bytes:
        return None, f"File exceeds the {max_mb:g} MB upload limit."

    head = uploaded_file.read(8)
    uploaded_file.seek(0)

    file_type = ALLOWED_EXTENSIONS[ext]
    if file_type == Document.FILE_TYPE_PDF and not head.startswith(b"%PDF-"):
        return None, "Invalid PDF file."
    if file_type == Document.FILE_TYPE_XLSX and not head.startswith(b"PK\x03\x04"):
        return None, "Invalid XLSX file."

    return file_type, None


# ---------------------------------------------------------------------------
# Home / document management
# ---------------------------------------------------------------------------

def index(request):
    _mark_stale_processing_documents()
    documents = Document.objects.all()
    return render(request, "ragapp/index.html", {"documents": documents})


@require_POST
def upload_document(request):
    uploaded_file = request.FILES.get("file")
    if not uploaded_file:
        return redirect("index")

    file_type, error = _validate_uploaded_file(uploaded_file)
    if error:
        return render(request, "ragapp/index.html", {
            "documents": Document.objects.all(),
            "error": error,
        })

    doc = Document.objects.create(
        title=Path(uploaded_file.name).stem,
        file=uploaded_file,
        file_type=file_type,
        status=Document.STATUS_PENDING,
    )

    # Ingest in background thread so the user isn't left waiting
    thread = threading.Thread(target=_ingest_document_async, args=(doc.id,), daemon=True)
    thread.start()

    return redirect("index")


def _ingest_document_async(doc_id: int):
    """Run ingestion outside the request cycle."""
    from services.rag_pipeline import delete_document_chunks, ingest_document, ingest_tabular_document
    from services.table_store import delete_table_db

    doc = Document.objects.get(id=doc_id)
    doc.status = Document.STATUS_PROCESSING
    doc.save(update_fields=["status"])

    try:
        if doc.file_type == Document.FILE_TYPE_PDF:
            count = ingest_document(doc.id, doc.title, doc.file.path)
            doc.status = Document.STATUS_READY
            doc.chunk_count = count
            doc.save(update_fields=["status", "chunk_count"])
            logger.info("Document %d ingested: %d chunks", doc.id, count)
        else:
            info = ingest_tabular_document(doc.id, doc.title, doc.file.path)
            doc.status = Document.STATUS_READY
            doc.chunk_count = info["chunk_count"]
            doc.row_count = info["row_count"]
            doc.schema_summary = info["schema_summary"]
            doc.table_db_path = info["table_db_path"]
            doc.save(update_fields=["status", "chunk_count", "row_count", "schema_summary", "table_db_path"])
            logger.info(
                "Tabular document %d ingested: %d/%d rows embedded",
                doc.id, info["embedded_rows"], info["row_count"],
            )
    except Exception as exc:
        logger.exception("Ingestion failed for document %d (%s)", doc.id, doc.file_type)
        try:
            delete_document_chunks(doc.id)
        except Exception:
            pass
        if doc.file_type != Document.FILE_TYPE_PDF:
            try:
                delete_table_db(doc.id, db_path=doc.table_db_path or None)
            except Exception:
                pass
        detail = str(exc).strip()
        if isinstance(exc, KeyError) or not detail:
            readable = f"Failed to process {doc.file_type.upper()} file ({type(exc).__name__}: {detail or 'missing data'})."
        else:
            readable = detail
        doc.status = Document.STATUS_ERROR
        doc.table_db_path = ""
        doc.error_message = readable
        doc.save(update_fields=["status", "table_db_path", "error_message"])


@require_POST
def delete_document(request, doc_id):
    doc = get_object_or_404(Document, id=doc_id)
    from services.rag_pipeline import delete_document_chunks
    from services.table_store import delete_table_db
    delete_document_chunks(doc.id)
    delete_table_db(doc.id, db_path=doc.table_db_path or None)
    doc.file.delete(save=False)
    doc.delete()
    return redirect("index")


def document_status(request, doc_id):
    """Polling endpoint — returns JSON status for a document."""
    _mark_stale_processing_documents()
    doc = get_object_or_404(Document, id=doc_id)
    summary = doc.schema_summary or {}
    return JsonResponse({
        "status": doc.status,
        "file_type": doc.file_type,
        "chunk_count": doc.chunk_count,
        "row_count": doc.row_count,
        "embedded_rows": summary.get("embedded_rows", doc.chunk_count),
        "embedding_truncated": bool(summary.get("embedding_truncated", False)),
        "error_message": doc.error_message,
    })


# ---------------------------------------------------------------------------
# Chat
# ---------------------------------------------------------------------------

def chat(request):
    session_id = request.session.get("chat_session_id")
    if session_id:
        try:
            session = ChatSession.objects.get(id=session_id)
        except ChatSession.DoesNotExist:
            session = ChatSession.objects.create()
            request.session["chat_session_id"] = session.id
    else:
        session = ChatSession.objects.create()
        request.session["chat_session_id"] = session.id

    messages = session.messages.all()
    ready_docs = Document.objects.filter(status=Document.STATUS_READY)
    doc_count = ready_docs.count()

    return render(request, "ragapp/chat.html", {
        "messages": messages,
        "session": session,
        "doc_count": doc_count,
        "ready_docs": ready_docs,
    })


@require_POST
def ask(request):
    """AJAX endpoint. Returns JSON {answer, sources}."""
    try:
        body = json.loads(request.body)
        question = body.get("question", "").strip()
    except (json.JSONDecodeError, AttributeError):
        return JsonResponse({"error": "Invalid request body."}, status=400)

    if not question:
        return JsonResponse({"error": "Question cannot be empty."}, status=400)

    raw_doc_id = body.get("doc_id")
    selected_doc_id = None
    if raw_doc_id not in (None, ""):
        if isinstance(raw_doc_id, bool) or not str(raw_doc_id).isdigit():
            return JsonResponse({"error": "Invalid doc_id."}, status=400)
        selected_doc_id = int(raw_doc_id)
        if selected_doc_id <= 0 or not Document.objects.filter(id=selected_doc_id, status=Document.STATUS_READY).exists():
            return JsonResponse({"error": "Selected document was not found or is not ready."}, status=400)

    session_id = request.session.get("chat_session_id")
    if session_id:
        try:
            session = ChatSession.objects.get(id=session_id)
        except ChatSession.DoesNotExist:
            session = ChatSession.objects.create()
            request.session["chat_session_id"] = session.id
    else:
        session = ChatSession.objects.create()
        request.session["chat_session_id"] = session.id

    # Save user message
    ChatMessage.objects.create(session=session, role=ChatMessage.ROLE_USER, content=question)

    route = "lookup"
    method_label = "Search"
    files: list[str] = []
    query_used = ""
    truncated = False
    table_result = None

    try:
        from services.rag_pipeline import answer_question
        result = answer_question(question, doc_id=selected_doc_id)
        answer = result["answer"]
        sources = result["sources"]
        route = result.get("route", "lookup")
        method_label = result.get("method_label", "SQL" if route == "sql" else "Search")
        files = result.get("files") or []
        query_used = result.get("query_used", "")
        truncated = bool(result.get("truncated", False))
        table_result = result.get("table_result")
    except Exception as exc:
        logger.exception("RAG pipeline error")
        answer = f"Sorry, an error occurred: {exc}"
        sources = []

    msg_meta = {
        "route": route,
        "method_label": method_label,
        "files": files,
        "query_used": query_used,
        "truncated": truncated,
    }

    # Save assistant message
    ChatMessage.objects.create(
        session=session,
        role=ChatMessage.ROLE_ASSISTANT,
        content=answer,
        sources=sources,
        metadata=msg_meta,
    )

    return JsonResponse({
        "answer": answer,
        "sources": sources,
        "route": route,
        "method_label": method_label,
        "files": files,
        "query_used": query_used,
        "truncated": truncated,
        "table_result": table_result,
    })


@require_POST
def clear_chat(request):
    session_id = request.session.get("chat_session_id")
    if session_id:
        ChatSession.objects.filter(id=session_id).delete()
    request.session.pop("chat_session_id", None)
    return redirect("chat")
