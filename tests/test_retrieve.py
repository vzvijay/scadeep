import shutil
from pathlib import Path

import pytest

import rag.ingest as ingest_module
import rag.rerank as rerank_module
from rag.config import PDF_DIR
from rag.ingest import ingest_pdf
from rag.retrieve import search

PDF_SOURCE = Path("/Users/vijayvyawhare/ScaDeep/DeepBugTriage.pdf")


@pytest.fixture(autouse=True)
def clean_data(tmp_path, monkeypatch):
    pdf_dir = tmp_path / "pdfs"
    chroma_dir = tmp_path / "chroma"
    pdf_dir.mkdir()
    chroma_dir.mkdir()
    monkeypatch.setattr("rag.config.PDF_DIR", pdf_dir)
    monkeypatch.setattr("rag.config.CHROMA_DIR", chroma_dir)
    monkeypatch.setattr("rag.ingest.PDF_DIR", pdf_dir)
    monkeypatch.setattr("rag.ingest.CHROMA_DIR", chroma_dir)
    ingest_module._client = None
    ingest_module._model = None
    rerank_module._reranker = None
    yield


@pytest.mark.skipif(not PDF_SOURCE.exists(), reason="DeepBugTriage.pdf not found")
def test_search_returns_relevant_chunks():
    dest = PDF_DIR / "DeepBugTriage.pdf"
    shutil.copy(PDF_SOURCE, dest)
    ingest_pdf(dest)
    results = search("What is DBRNN-A?", top_k=3)
    assert len(results) > 0
    assert "text" in results[0]
    assert "source_pdf" in results[0]
    assert "page" in results[0]
    assert "score" in results[0]
    assert "retrieval_score" in results[0]
    assert "rerank_score" in results[0]
    assert results[0]["score"] == results[0]["rerank_score"]


def test_search_empty_index_returns_empty():
    results = search("anything", top_k=5)
    assert results == []
