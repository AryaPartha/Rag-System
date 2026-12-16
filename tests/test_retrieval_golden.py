"""
Golden-dataset retrieval regression tests.

If a change to chunking, the embedding model or retrieval makes the right
passage stop showing up in the top-k, these fail and CI reports which cases.
"""

import pytest

from evaluation import harness

GOLDEN = harness.load_golden()


@pytest.mark.parametrize("case", GOLDEN["cases"], ids=lambda c: c["id"])
def test_golden_case_retrieves_expected_chunk(rag_index, case):
    result = harness.evaluate_case(case, top_k=3)
    assert result["chunk_hit"], (
        f"{case['id']}: expected a chunk from '{case['expected_source']}' containing "
        f"'{case['must_contain']}', but top-3 sources were {result['retrieved_sources']}"
    )


def test_aggregate_hit_rates_meet_thresholds(rag_index):
    summary = harness.evaluate_all(top_k=3)
    t = GOLDEN["thresholds"]
    assert summary["source_hit_rate"] >= t["source_hit_rate"], summary["source_hit_rate"]
    assert summary["chunk_hit_rate"] >= t["chunk_hit_rate"], summary["chunk_hit_rate"]


def test_unrelated_question_scores_lower_than_related(rag_index):
    from services import rag_pipeline as rp

    related = rp.retrieve_chunks("What temperature is used for generation?", top_k=1)[0]["score"]
    unrelated = rp.retrieve_chunks("Who won the 1998 football world cup final?", top_k=1)[0]["score"]
    assert related > unrelated
