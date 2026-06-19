from rag.chunker import chunk_pages


def test_chunk_pages_splits_long_text():
    pages = [
        {"text": "First paragraph.\n\n" + ("word " * 600), "metadata": {"page": 1}},
    ]
    chunks = chunk_pages(pages, doc_id="TestDoc", source_pdf="TestDoc.pdf")
    assert len(chunks) >= 2
    assert chunks[0]["metadata"]["doc_id"] == "TestDoc"
    assert chunks[0]["metadata"]["source_pdf"] == "TestDoc.pdf"
    assert chunks[0]["metadata"]["page"] == 1
    assert "chunk_index" in chunks[0]["metadata"]


def test_chunk_pages_preserves_short_page():
    pages = [{"text": "Short text.", "metadata": {"page": 3}}]
    chunks = chunk_pages(pages, doc_id="TestDoc", source_pdf="TestDoc.pdf")
    assert len(chunks) == 1
    assert chunks[0]["text"] == "Short text."
    assert chunks[0]["metadata"]["page"] == 3
