"""
ragapp/views.py

Three views:
  - index          GET  /            — home + upload form
  - upload_document POST /upload/    — ingest a PDF
  - delete_document POST /delete/<id>/
  - chat           GET  /chat/       — chat UI
  - ask            POST /ask/        — AJAX endpoint, returns JSON
"""

import json
import logging
import threading

from django.conf import settings
from django.http import JsonResponse
from django.shortcuts import render, redirect, get_object_or_404
from django.views.decorators.http import require_POST, require_GET

from .models import Document, ChatSession, ChatMessage

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Home / document management
# ---------------------------------------------------------------------------

def index(request):
    documents = Document.objects.all()
    return render(request, "ragapp/index.html", {"documents": documents})


@require_POST
def upload_document(request):
    uploaded_file = request.FILES.get("file")
    if not uploaded_file:
        return redirect("index")

    if not uploaded_file.name.lower().endswith(".pdf"):
        return render(request, "ragapp/index.html", {
            "documents": Document.objects.all(),
            "error": "Only PDF files are supported.",
        })

    doc = Document.objects.create(
        title=uploaded_file.name.replace(".pdf", ""),
        file=uploaded_file,
        status=Document.STATUS_PENDING,
    )

    # Ingest in background thread so the user isn't left waiting
    thread = threading.Thread(target=_ingest_document_async, args=(doc.id,), daemon=True)
    thread.start()

    return redirect("index")


def _ingest_document_async(doc_id: int):
    """Run ingestion outside the request cycle."""
    from services.rag_pipeline import ingest_document

    doc = Document.objects.get(id=doc_id)
    doc.status = Document.STATUS_PROCESSING
    doc.save(update_fields=["status"])

    try:
        count = ingest_document(doc.id, doc.title, doc.file.path)
        doc.status = Document.STATUS_READY
        doc.chunk_count = count
        doc.save(update_fields=["status", "chunk_count"])
        logger.info("Document %d ingested: %d chunks", doc.id, count)
    except Exception as exc:
        logger.exception("Ingestion failed for document %d", doc.id)
        doc.status = Document.STATUS_ERROR
        doc.error_message = str(exc)
        doc.save(update_fields=["status", "error_message"])


@require_POST
def delete_document(request, doc_id):
    doc = get_object_or_404(Document, id=doc_id)
    from services.rag_pipeline import delete_document_chunks
    delete_document_chunks(doc.id)
    doc.file.delete(save=False)
    doc.delete()
    return redirect("index")


def document_status(request, doc_id):
    """Polling endpoint — returns JSON status for a document."""
    doc = get_object_or_404(Document, id=doc_id)
    return JsonResponse({
        "status": doc.status,
        "chunk_count": doc.chunk_count,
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
    doc_count = Document.objects.filter(status=Document.STATUS_READY).count()

    return render(request, "ragapp/chat.html", {
        "messages": messages,
        "session": session,
        "doc_count": doc_count,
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

    try:
        from services.rag_pipeline import answer_question
        result = answer_question(question)
        answer = result["answer"]
        sources = result["sources"]
    except Exception as exc:
        logger.exception("RAG pipeline error")
        answer = f"Sorry, an error occurred: {exc}"
        sources = []

    # Save assistant message
    ChatMessage.objects.create(
        session=session,
        role=ChatMessage.ROLE_ASSISTANT,
        content=answer,
        sources=sources,
    )

    return JsonResponse({"answer": answer, "sources": sources})


@require_POST
def clear_chat(request):
    session_id = request.session.get("chat_session_id")
    if session_id:
        ChatSession.objects.filter(id=session_id).delete()
    request.session.pop("chat_session_id", None)
    return redirect("chat")
