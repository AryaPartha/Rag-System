"""
Evaluation harness for the RAG retrieval step.

Builds a throw-away ChromaDB index from evaluation/corpus, then checks every
golden case: does a retrieved chunk from the expected source contain the
expected phrase? Used by the pytest suite and by evaluation/run_eval.py.
"""

import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORPUS_DIR = HERE / "corpus"
GOLDEN_PATH = HERE / "golden_dataset.json"


def _setup_django():
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")
    import django
    django.setup()


def load_golden() -> dict:
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


def build_index(chroma_dir, chunk_size=None, embedder="real") -> int:
    """Ingest the corpus into a fresh ChromaDB directory. Returns total chunks."""
    _setup_django()
    from django.conf import settings
    from services import rag_pipeline as rp

    settings.CHROMA_DIR = str(chroma_dir)
    rp._collection = None
    rp._chroma_client = None
    if embedder == "hash":
        from evaluation.fake_embedder import HashEmbedder
        rp._embedder = HashEmbedder()
    else:
        rp._embedder = None  # loaded lazily by the pipeline (real model)

    total = 0
    for i, path in enumerate(sorted(CORPUS_DIR.glob("*.txt")), start=1):
        total += rp.ingest_text(i, path.stem, path.read_text(encoding="utf-8"), chunk_size=chunk_size)
    return total


def evaluate_case(case: dict, top_k: int = 3) -> dict:
    from services import rag_pipeline as rp

    chunks = rp.retrieve_chunks(case["question"], top_k=top_k)
    expected = case["expected_source"]
    phrase = case["must_contain"].lower()

    source_hit = any(c["title"] == expected for c in chunks)
    rank = None
    for i, c in enumerate(chunks, start=1):
        if c["title"] == expected and phrase in c["text"].lower():
            rank = i
            break
    return {
        "id": case["id"],
        "question": case["question"],
        "expected_source": expected,
        "retrieved_sources": [c["title"] for c in chunks],
        "source_hit": source_hit,
        "chunk_hit": rank is not None,
        "rank": rank,
    }


def evaluate_all(top_k: int = 3) -> dict:
    cases = load_golden()["cases"]
    results = [evaluate_case(c, top_k=top_k) for c in cases]
    n = len(results)
    return {
        "top_k": top_k,
        "cases": n,
        "source_hit_rate": round(sum(r["source_hit"] for r in results) / n, 3),
        "chunk_hit_rate": round(sum(r["chunk_hit"] for r in results) / n, 3),
        "mrr": round(sum((1 / r["rank"]) if r["rank"] else 0 for r in results) / n, 3),
        "results": results,
    }
