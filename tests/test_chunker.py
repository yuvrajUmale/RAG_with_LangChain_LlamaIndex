from langchain_core.documents import Document

from src.ingest.chunker import chunk_documents


def _make_doc(word_count: int) -> Document:
    text = " ".join(f"word{i}" for i in range(word_count))
    return Document(page_content=text, metadata={"source": "test.txt"})


def test_short_document_stays_single_chunk():
    doc = _make_doc(50)
    chunks = chunk_documents([doc])
    assert len(chunks) == 1
    assert chunks[0].metadata["word_count"] == 50


def test_long_document_splits_on_word_boundaries():
    doc = _make_doc(1000)
    chunks = chunk_documents([doc])
    assert len(chunks) > 1
    for chunk in chunks:
        # never split mid-word: every token in the chunk is a full "wordN" token
        for token in chunk.page_content.split():
            assert token.startswith("word")


def test_chunks_have_overlap():
    doc = _make_doc(1000)
    chunks = chunk_documents([doc])
    first_words = chunks[0].page_content.split()
    second_words = chunks[1].page_content.split()
    overlap = set(first_words) & set(second_words)
    assert overlap, "expected overlapping words between consecutive chunks"
    assert len(overlap) <= 60, "overlap should be roughly bounded by chunk_overlap_words"


def test_chunk_index_and_metadata_preserved():
    doc = _make_doc(1000)
    doc.metadata["title"] = "Example"
    chunks = chunk_documents([doc])
    assert [c.metadata["chunk_index"] for c in chunks] == list(range(len(chunks)))
    assert all(c.metadata["title"] == "Example" for c in chunks)
