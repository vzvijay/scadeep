import shutil
from pathlib import Path

import pytest

import rag.ingest as ingest_module
from rag.config import PDF_DIR
from rag.ingest import get_collection, ingest_pdf

PDF_SOURCE = Path("/Users/vijayvyawhare/ScaDeep/DeepBugTriage.pdf")


@pytest.fixture(autouse=True)
def clean_data(tmp_path, monkeypatch):
    """Use isolated data dirs for each test."""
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
    yield


@pytest.mark.skipif(not PDF_SOURCE.exists(), reason="DeepBugTriage.pdf not found")
def test_ingest_pdf_indexes_chunks():
    dest = PDF_DIR / "DeepBugTriage.pdf"
    shutil.copy(PDF_SOURCE, dest)
    result = ingest_pdf(dest)
    assert result["chunk_count"] > 0
    collection = get_collection()
    assert collection.count() == result["chunk_count"]


@pytest.mark.skipif(not PDF_SOURCE.exists(), reason="DeepBugTriage.pdf not found")
def test_reingest_replaces_old_chunks():
    dest = PDF_DIR / "DeepBugTriage.pdf"
    shutil.copy(PDF_SOURCE, dest)
    first = ingest_pdf(dest)
    second = ingest_pdf(dest)
    collection = get_collection()
    assert collection.count() == second["chunk_count"]
    assert first["chunk_count"] == second["chunk_count"]
