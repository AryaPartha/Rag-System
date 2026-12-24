"""
Tool logic for the MCP RAG server (document search + tabular SQL).

Kept separate from the MCP wiring (server.py) so it can be unit tested without
a running server. Every call returns a structured dict:

    {"ok": True,  ...}
    {"ok": False, "error": {"code": str, "message": str, "retryable": bool}}

Error codes: unauthorized, server_misconfigured, invalid_argument, not_found,
invalid_query, retrieval_unavailable (transient, retried then reported),
internal_error.
"""

import hmac
import logging
import os
import time

logger = logging.getLogger(__name__)

MAX_QUERY_CHARS = 1000
MAX_TOP_K = 10
RETRYABLE_EXCEPTIONS = (ConnectionError, TimeoutError, OSError)


class ToolError(Exception):
    def __init__(self, code: str, message: str, retryable: bool = False):
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable

    def to_dict(self) -> dict:
        return {"ok": False, "error": {"code": self.code, "message": self.message, "retryable": self.retryable}}


def check_api_key(api_key: str | None) -> None:
    """Constant-time comparison against MCP_API_KEY from the environment."""
    expected = os.getenv("MCP_API_KEY", "")
    if not expected:
        raise ToolError("server_misconfigured", "MCP_API_KEY is not set on the server.")
    if not api_key or not hmac.compare_digest(api_key.encode(), expected.encode()):
        raise ToolError("unauthorized", "Missing or invalid API key.")


def call_with_retries(fn, *args, attempts: int = 3, base_delay: float = 0.2, sleep=time.sleep, **kwargs):
    """Call fn, retrying transient failures with exponential backoff (0.2s, 0.4s, ...)."""
    last_exc = None
    for attempt in range(1, attempts + 1):
        try:
            return fn(*args, **kwargs)
        except RETRYABLE_EXCEPTIONS as exc:
            last_exc = exc
            logger.warning("Transient failure (attempt %d/%d): %s", attempt, attempts, exc)
            if attempt < attempts:
                sleep(base_delay * (2 ** (attempt - 1)))
    raise ToolError(
        "retrieval_unavailable",
        f"Retrieval failed after {attempts} attempts: {last_exc}",
        retryable=True,
    )


def _default_retriever(query: str, top_k: int) -> list[dict]:
    from services.rag_pipeline import retrieve_chunks
    return retrieve_chunks(query, top_k=top_k)


def _default_table_provider() -> list[dict]:
    from ragapp.models import Document
    qs = Document.objects.filter(
        status=Document.STATUS_READY,
        file_type__in=[Document.FILE_TYPE_CSV, Document.FILE_TYPE_XLSX],
    ).exclude(table_db_path="")
    return [
        {
            "doc_id": d.id,
            "title": d.title,
            "file_type": d.file_type,
            "row_count": d.row_count,
            "schema_summary": d.schema_summary or {},
        }
        for d in qs
    ]


def _default_db_resolver(doc_id: int) -> str | None:
    from ragapp.models import Document
    doc = Document.objects.filter(
        id=doc_id,
        status=Document.STATUS_READY,
        file_type__in=[Document.FILE_TYPE_CSV, Document.FILE_TYPE_XLSX],
    ).exclude(table_db_path="").first()
    return doc.table_db_path if doc else None


def search_documents(
    query: str,
    top_k: int = 3,
    api_key: str | None = None,
    retriever=None,
    sleep=time.sleep,
) -> dict:
    """Search the document index. See module docstring for the response shape."""
    try:
        check_api_key(api_key)

        if not isinstance(query, str) or not query.strip():
            raise ToolError("invalid_argument", "query must be a non-empty string.")
        if len(query) > MAX_QUERY_CHARS:
            raise ToolError("invalid_argument", f"query is longer than {MAX_QUERY_CHARS} characters.")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= MAX_TOP_K:
            raise ToolError("invalid_argument", f"top_k must be an integer between 1 and {MAX_TOP_K}.")

        chunks = call_with_retries(retriever or _default_retriever, query.strip(), top_k, sleep=sleep)
        results = [
            {"title": c["title"], "text": c["text"], "score": c["score"], "doc_id": c.get("doc_id")}
            for c in chunks
        ]
        return {"ok": True, "count": len(results), "results": results}

    except ToolError as err:
        return err.to_dict()
    except Exception as exc:  # unexpected: report, don't crash the server
        logger.exception("search_documents failed")
        return ToolError("internal_error", f"Unexpected error: {type(exc).__name__}").to_dict()


def list_tables(
    api_key: str | None = None,
    table_provider=None,
) -> dict:
    """List ready CSV/XLSX documents and their schema summaries (no file paths)."""
    try:
        check_api_key(api_key)
        raw_tables = (table_provider or _default_table_provider)()
        tables = [
            {
                "doc_id": t["doc_id"],
                "title": t["title"],
                "file_type": t["file_type"],
                "row_count": t["row_count"],
                "schema_summary": t.get("schema_summary") or {},
            }
            for t in raw_tables
        ]
        return {"ok": True, "count": len(tables), "tables": tables}
    except ToolError as err:
        return err.to_dict()
    except Exception as exc:
        logger.exception("list_tables failed")
        return ToolError("internal_error", f"Unexpected error: {type(exc).__name__}").to_dict()


def query_table(
    doc_id: int,
    sql: str,
    api_key: str | None = None,
    db_resolver=None,
    max_rows: int | None = None,
    timeout_sec: float | None = None,
) -> dict:
    """
    Run a read-only SQLite SELECT/WITH query against a ready tabular document.
    Resolves the database path strictly on the server from doc_id.
    """
    from services.table_store import TableQueryError, execute_readonly_sql

    try:
        check_api_key(api_key)

        if isinstance(doc_id, bool) or not isinstance(doc_id, int) or doc_id <= 0:
            raise ToolError("invalid_argument", "doc_id must be a positive integer.")
        if not isinstance(sql, str) or not sql.strip():
            raise ToolError("invalid_argument", "sql must be a non-empty string.")

        db_path = (db_resolver or _default_db_resolver)(doc_id)
        if not db_path:
            raise ToolError("not_found", f"No ready tabular document found for doc_id={doc_id}.")

        try:
            res = execute_readonly_sql(db_path, sql, max_rows=max_rows, timeout_sec=timeout_sec)
        except TableQueryError as exc:
            raise ToolError("invalid_query", str(exc)) from exc

        return {
            "ok": True,
            "doc_id": doc_id,
            "sql": res.sql,
            "columns": res.columns,
            "rows": res.rows,
            "row_count": res.row_count,
            "truncated": res.truncated,
        }
    except ToolError as err:
        return err.to_dict()
    except Exception as exc:
        logger.exception("query_table failed")
        return ToolError("internal_error", f"Unexpected error: {type(exc).__name__}").to_dict()
