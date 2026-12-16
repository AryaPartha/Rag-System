import asyncio
import json

import pytest

from mcp_server import tools

CHUNKS = [
    {"title": "chunking", "text": "Chunks are about 500 characters.", "score": 0.91, "doc_id": 1},
    {"title": "embeddings", "text": "Vectors have 384 dimensions.", "score": 0.55, "doc_id": 2},
]


@pytest.fixture(autouse=True)
def api_key(monkeypatch):
    monkeypatch.setenv("MCP_API_KEY", "secret")


def good_retriever(query, top_k):
    return CHUNKS[:top_k]


def test_returns_structured_results():
    res = tools.search_documents("chunk size?", top_k=2, api_key="secret", retriever=good_retriever)
    assert res["ok"] and res["count"] == 2
    assert res["results"][0] == {"title": "chunking", "text": CHUNKS[0]["text"], "score": 0.91, "doc_id": 1}


@pytest.mark.parametrize("key", [None, "", "wrong"])
def test_rejects_bad_api_key(key):
    res = tools.search_documents("q", api_key=key, retriever=good_retriever)
    assert res == {"ok": False, "error": {"code": "unauthorized", "message": "Missing or invalid API key.", "retryable": False}}


def test_server_without_key_configured_is_reported(monkeypatch):
    monkeypatch.delenv("MCP_API_KEY")
    res = tools.search_documents("q", api_key="anything", retriever=good_retriever)
    assert res["error"]["code"] == "server_misconfigured"


@pytest.mark.parametrize("query,top_k", [("", 3), ("   ", 3), ("x" * 1001, 3), ("ok", 0), ("ok", 11), ("ok", "3"), ("ok", True)])
def test_invalid_arguments(query, top_k):
    res = tools.search_documents(query, top_k=top_k, api_key="secret", retriever=good_retriever)
    assert res["ok"] is False and res["error"]["code"] == "invalid_argument"


def test_retries_transient_failures_then_succeeds():
    calls, sleeps = [], []

    def flaky(query, top_k):
        calls.append(1)
        if len(calls) < 3:
            raise ConnectionError("chroma busy")
        return CHUNKS

    res = tools.search_documents("q", api_key="secret", retriever=flaky, sleep=sleeps.append)
    assert res["ok"] and len(calls) == 3
    assert sleeps == [0.2, 0.4]  # exponential backoff


def test_gives_up_after_max_attempts_with_retryable_error():
    calls = []

    def always_down(query, top_k):
        calls.append(1)
        raise TimeoutError("timed out")

    res = tools.search_documents("q", api_key="secret", retriever=always_down, sleep=lambda s: None)
    assert len(calls) == 3
    assert res["error"]["code"] == "retrieval_unavailable" and res["error"]["retryable"] is True


def test_unexpected_errors_are_not_retried_and_do_not_leak_details():
    calls = []

    def buggy(query, top_k):
        calls.append(1)
        raise ValueError("secret internal detail")

    res = tools.search_documents("q", api_key="secret", retriever=buggy)
    assert len(calls) == 1
    assert res["error"]["code"] == "internal_error"
    assert "secret internal detail" not in json.dumps(res)


def test_registered_mcp_tool_end_to_end(monkeypatch):
    """Call the tool through the MCP server object, as an MCP client would."""
    from mcp_server import server

    monkeypatch.setattr(tools, "_default_retriever", good_retriever)
    result = asyncio.run(server.mcp.call_tool("search_documents", {"query": "chunk size?", "top_k": 1, "api_key": "secret"}))
    payload = json.loads(result.content[0].text)
    assert payload["ok"] and payload["results"][0]["title"] == "chunking"

    listed = asyncio.run(server.mcp.list_tools())
    names = [t.name for t in getattr(listed, "tools", listed)]
    assert "search_documents" in names
