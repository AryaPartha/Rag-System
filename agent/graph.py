"""
LangGraph agent: retrieve -> answer -> check, with a bounded retry loop.

    START -> retrieve -> answer -> check --(grounded or out of attempts)--> END
                ^                     |
                +---(not grounded)----+     (retry widens top_k by 2)

The retriever and the LLM are injected so the graph can be tested without
network access. The "check" node is a cheap lexical grounding heuristic (does
the answer's vocabulary appear in the retrieved context?), not an LLM judge.
"""

import os
import re
from typing import Callable, TypedDict

from langgraph.graph import END, START, StateGraph

REFUSAL_MARKERS = ("not in the context", "not mentioned", "cannot find", "can't find", "no information")
STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "of", "to", "in", "on", "and", "or", "for", "it",
    "that", "this", "with", "as", "by", "at", "be", "from", "its", "has", "have", "uses", "used",
}

Retriever = Callable[[str, int], list]
LLM = Callable[[str], str]


class AgentState(TypedDict, total=False):
    question: str
    top_k: int
    attempts: int
    chunks: list
    answer: str
    grounded: bool
    refused: bool
    trace: list


def _content_words(text: str) -> set:
    return {w for w in re.findall(r"[a-z0-9_]+(?:[-.][a-z0-9_]+)*", text.lower()) if w not in STOPWORDS and len(w) > 2}


def grounding_score(answer: str, chunks: list) -> float:
    """Fraction of the answer's content words that appear in the retrieved context."""
    words = _content_words(answer)
    if not words:
        return 0.0
    context = _content_words(" ".join(c["text"] for c in chunks))
    return len(words & context) / len(words)


def build_prompt(question: str, chunks: list) -> str:
    context = "\n\n---\n\n".join(f"[Source {i}: {c['title']}]\n{c['text']}" for i, c in enumerate(chunks, 1))
    return (
        "Answer the question using ONLY the context below. "
        "If the answer is not in the context, say it is not in the context.\n\n"
        f"CONTEXT:\n{context}\n\nQUESTION: {question}\n\nANSWER:"
    )


def build_graph(retriever: Retriever, llm: LLM, max_attempts: int = 2, min_grounding: float = 0.6):
    def retrieve(state: AgentState) -> AgentState:
        attempts = state.get("attempts", 0)
        top_k = state.get("top_k", 3) + (2 if attempts else 0)
        chunks = retriever(state["question"], top_k)
        return {"chunks": chunks, "top_k": top_k, "attempts": attempts + 1,
                "trace": state.get("trace", []) + ["retrieve"]}

    def answer(state: AgentState) -> AgentState:
        chunks = state.get("chunks", [])
        if not chunks:
            text = "The answer is not in the context: no relevant documents were found."
        else:
            text = llm(build_prompt(state["question"], chunks))
        return {"answer": text, "trace": state["trace"] + ["answer"]}

    def check(state: AgentState) -> AgentState:
        text = state["answer"]
        refused = any(m in text.lower() for m in REFUSAL_MARKERS)
        grounded = refused or grounding_score(text, state.get("chunks", [])) >= min_grounding
        return {"grounded": grounded, "refused": refused, "trace": state["trace"] + ["check"]}

    def route(state: AgentState) -> str:
        if state["grounded"] or state["attempts"] >= max_attempts:
            return END
        return "retrieve"

    g = StateGraph(AgentState)
    g.add_node("retrieve", retrieve)
    g.add_node("answer", answer)
    g.add_node("check", check)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "answer")
    g.add_edge("answer", "check")
    g.add_conditional_edges("check", route, {"retrieve": "retrieve", END: END})
    return g.compile()


def make_tool_retriever(api_key: str | None = None) -> Retriever:
    """Retriever that calls the MCP document-search tool logic (auth, retries, errors included)."""
    from mcp_server.tools import search_documents

    key = api_key if api_key is not None else os.getenv("MCP_API_KEY", "")

    def retriever(question: str, top_k: int) -> list:
        res = search_documents(question, top_k=top_k, api_key=key)
        if not res["ok"]:
            raise RuntimeError(f"search_documents failed: {res['error']['code']}: {res['error']['message']}")
        return res["results"]

    return retriever


def run_agent(question: str, retriever: Retriever, llm: LLM, top_k: int = 3) -> AgentState:
    return build_graph(retriever, llm).invoke({"question": question, "top_k": top_k})
