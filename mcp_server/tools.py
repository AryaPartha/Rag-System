"""
Tool logic for the MCP document-search server.

Kept separate from the MCP wiring (server.py) so it can be unit tested without
a running server. Every call returns a structured dict:

    {"ok": True,  "count": n, "results": [{"title", "text", "score", "doc_id"}, ...]}
    {"ok": False, "error": {"code": str, "message": str, "retryable": bool}}

Error codes: unauthorized, server_misconfigured, invalid_argument,
retrieval_unavailable (transient, retried then reported), internal_error.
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
