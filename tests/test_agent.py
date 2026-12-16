import pytest

from agent.graph import build_graph, grounding_score, make_tool_retriever

CHUNKS = [{"title": "chunking", "text": "The pipeline targets about 500 characters per chunk.", "score": 0.9}]


def run(retriever, llm, **kw):
    return build_graph(retriever, llm, **kw).invoke({"question": "How big is a chunk?", "top_k": 3})


def test_happy_path_runs_nodes_in_order():
    out = run(lambda q, k: CHUNKS, lambda p: "Each chunk is about 500 characters per chunk.")
    assert out["trace"] == ["retrieve", "answer", "check"]
    assert out["grounded"] is True and out["attempts"] == 1


def test_ungrounded_answer_triggers_retry_with_wider_top_k():
    seen_top_k = []
    answers = iter(["Quantum flux capacitors orbit Jupiter.", "Each chunk is about 500 characters per chunk."])

    def retriever(q, k):
        seen_top_k.append(k)
        return CHUNKS

    out = run(retriever, lambda p: next(answers))
    assert seen_top_k == [3, 5]
    assert out["trace"] == ["retrieve", "answer", "check", "retrieve", "answer", "check"]
    assert out["grounded"] is True and out["attempts"] == 2


def test_stops_after_max_attempts_even_if_never_grounded():
    out = run(lambda q, k: CHUNKS, lambda p: "Quantum flux capacitors orbit Jupiter.", max_attempts=2)
    assert out["attempts"] == 2 and out["grounded"] is False


def test_no_chunks_gives_a_refusal_without_calling_the_llm():
    def llm(prompt):
        raise AssertionError("LLM must not be called without context")

    out = run(lambda q, k: [], llm, max_attempts=1)
    assert out["refused"] is True and "not in the context" in out["answer"]


def test_explicit_refusal_counts_as_grounded():
    out = run(lambda q, k: CHUNKS, lambda p: "That is not in the context.")
    assert out["grounded"] is True and out["refused"] is True and out["attempts"] == 1


def test_grounding_score_bounds():
    assert grounding_score("chunk characters pipeline", CHUNKS) == 1.0
    assert grounding_score("zebra giraffe", CHUNKS) == 0.0
    assert grounding_score("", CHUNKS) == 0.0


def test_tool_retriever_returns_results_and_raises_on_tool_errors(monkeypatch):
    from mcp_server import tools

    monkeypatch.setenv("MCP_API_KEY", "secret")
    monkeypatch.setattr(tools, "_default_retriever", lambda q, k: CHUNKS)
    assert make_tool_retriever("secret")("How big is a chunk?", 3)[0]["title"] == "chunking"
    with pytest.raises(RuntimeError, match="unauthorized"):
        make_tool_retriever("wrong")("How big is a chunk?", 3)
