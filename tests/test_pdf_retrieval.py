import datetime as dt

import pytest

from evaluation.fake_embedder import HashEmbedder
from services import rag_pipeline as rp

FAKE_RESUME = """
ALEX RIVERA
alex.rivera@example.com

SUMMARY
Software engineer building backend APIs and search pipelines.

EDUCATION
Northbridge Institute of Technology
B.Tech in Computer Science and Engineering
CGPA: 8.7 / 10
2020 - 2024

EXPERIENCE
Helios Systems — Backend Engineer
June 2024 - Present
Built REST services in Python and Django. Reduced p95 latency by 35%.
Worked on PostgreSQL indexing, Redis caching, and evaluation pipelines.

SKILLS
Python, Django, SQL, Docker
""".strip()

FAKE_RESUME_GOLDEN = [
    {"id": "college", "question": "college name", "must_contain": "Northbridge Institute of Technology", "section": "EDUCATION"},
    {"id": "cgpa", "question": "What is the CGPA?", "must_contain": "8.7 / 10", "section": "EDUCATION"},
    {"id": "degree", "question": "What is the degree?", "must_contain": "B.Tech in Computer Science", "section": "EDUCATION"},
    {"id": "experience", "question": "Where does Alex work and since when?", "must_contain": "June 2024 - Present", "section": "EXPERIENCE"},
]


@pytest.fixture
def temp_chroma(tmp_path, settings):
    settings.CHROMA_DIR = str(tmp_path / "chroma")
    rp._collection = None
    rp._chroma_client = None
    rp._embedder = HashEmbedder()
    return settings


def test_section_chunking_keeps_heading_in_every_chunk():
    long_exp = " ".join(f"Delivered backend milestone {i} with reliable metrics." for i in range(20))
    text = f"EDUCATION\nNorthbridge Institute\nCGPA: 8.7\n\nEXPERIENCE\n{long_exp}"
    chunks = rp.chunk_by_sections(text, chunk_size=300)

    edu_chunks = [c for c in chunks if c["section"] == "EDUCATION"]
    exp_chunks = [c for c in chunks if c["section"] == "EXPERIENCE"]
    assert len(edu_chunks) == 1
    assert edu_chunks[0]["text"].startswith("EDUCATION\n")
    assert len(exp_chunks) > 1
    assert all(c["text"].startswith("EXPERIENCE\n") for c in exp_chunks)


def test_build_prompt_includes_todays_date():
    prompt = rp.build_prompt(
        "How many months of experience?",
        [{"title": "resume", "text": "June 2024 - Present"}],
        today=dt.date(2026, 12, 24),
    )
    assert "2026-12-24" in prompt


def test_small_doc_sends_full_text_to_llm(temp_chroma, monkeypatch):
    rp.ingest_text(1, "fake_resume", FAKE_RESUME, section_aware=True)
    captured = {}

    def fake_llm(prompt):
        captured["prompt"] = prompt
        return "Northbridge Institute of Technology"

    monkeypatch.setattr(rp, "call_llm", fake_llm)
    res = rp.answer_question("What is the college name?")
    assert "Northbridge Institute of Technology" in captured["prompt"]
    assert "8.7 / 10" in captured["prompt"]
    assert "June 2024 - Present" in captured["prompt"]
    assert res["answer"] == "Northbridge Institute of Technology"


def test_large_doc_uses_hybrid_bm25_and_vector_top_5(temp_chroma):
    filler = " ".join(f"Filler paragraph {i} about cloud infrastructure and deployments." for i in range(200))
    big_doc = f"{FAKE_RESUME}\n\nNOTES\n{filler}"
    rp.ingest_text(1, "big_resume", big_doc, chunk_size=400, section_aware=True)

    # Full-text fast path must NOT trigger for docs > 8000 chars.
    assert rp._get_full_text_chunks_if_small(max_chars=8000) is None

    # Hybrid search returns top 5 and catches exact keyword matches via BM25.
    hits = rp.retrieve_hybrid_chunks("CGPA", top_k=5)
    assert len(hits) == 5
    assert any("8.7 / 10" in h["text"] for h in hits)


@pytest.mark.parametrize("case", FAKE_RESUME_GOLDEN, ids=lambda c: c["id"])
def test_synthetic_resume_golden_cases(temp_chroma, case):
    rp.ingest_text(1, "fake_resume", FAKE_RESUME, section_aware=True)
    hits = rp.retrieve_hybrid_chunks(case["question"], top_k=5)
    assert any(
        case["must_contain"].lower() in h["text"].lower() and h.get("section") == case["section"]
        for h in hits
    ), f"Missed {case['id']}: got {hits}"
