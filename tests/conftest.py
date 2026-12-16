import os

import pytest

from evaluation import harness


@pytest.fixture(scope="session")
def embedder_kind() -> str:
    """'real' (default, used in CI) or 'hash' (offline stand-in, for sandboxes without internet)."""
    return os.getenv("RAG_EMBEDDER", "real")


@pytest.fixture(scope="session")
def rag_index(tmp_path_factory, embedder_kind):
    """A throw-away ChromaDB index built from evaluation/corpus."""
    path = tmp_path_factory.mktemp("chroma")
    n = harness.build_index(path, embedder=embedder_kind)
    assert n > 0, "corpus produced no chunks"
    return n
