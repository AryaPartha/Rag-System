from services.rag_pipeline import chunk_text, clean_text


def test_clean_text_collapses_whitespace_and_blank_lines():
    raw = "Hello   world.\n\n\n\nSecond   paragraph."
    assert clean_text(raw) == "Hello world.\n\nSecond paragraph."


def test_chunks_respect_size_and_drop_tiny_fragments():
    text = " ".join(f"Sentence number {i} is a reasonably ordinary sentence." for i in range(40))
    chunks = chunk_text(text, chunk_size=200)
    assert len(chunks) > 1
    assert all(len(c) > 20 for c in chunks)
    # one sentence may overflow slightly because of the overlap prefix, but never wildly
    assert max(len(c) for c in chunks) < 200 * 1.6


def test_chunks_overlap_with_previous_chunk():
    text = " ".join(f"Sentence number {i} is a reasonably ordinary sentence." for i in range(40))
    chunks = chunk_text(text, chunk_size=200)
    overlap = 200 // 5
    for prev, nxt in zip(chunks, chunks[1:]):
        assert prev[-overlap:].strip()[:15] in nxt


def test_short_text_is_a_single_chunk():
    assert chunk_text("This is one short sentence that fits easily.", chunk_size=500) == [
        "This is one short sentence that fits easily."
    ]
