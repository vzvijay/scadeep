from __future__ import annotations

from pathlib import Path

import chromadb
import pymupdf4llm
from sentence_transformers import SentenceTransformer

from rag.chunker import chunk_pages
from rag.config import CHROMA_COLLECTION, CHROMA_DIR, EMBEDDING_MODEL, PDF_DIR

_model: SentenceTransformer | None = None
_client: chromadb.PersistentClient | None = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


def get_collection():
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return _client.get_or_create_collection(
        name=CHROMA_COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )


def _extract_pages(pdf_path: Path) -> list[dict]:
    raw_pages = pymupdf4llm.to_markdown(str(pdf_path), page_chunks=True)
    pages = []
    for i, page in enumerate(raw_pages):
        pages.append({
            "text": page["text"],
            "metadata": {"page": page.get("metadata", {}).get("page", i + 1)},
        })
    return pages


def _delete_doc_chunks(collection, doc_id: str) -> None:
    existing = collection.get(where={"doc_id": doc_id})
    if existing["ids"]:
        collection.delete(ids=existing["ids"])


def ingest_pdf(pdf_path: Path) -> dict:
    pdf_path = Path(pdf_path)
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a PDF file, got: {pdf_path.suffix}")

    doc_id = pdf_path.stem
    source_pdf = pdf_path.name

    pages = _extract_pages(pdf_path)
    chunks = chunk_pages(pages, doc_id=doc_id, source_pdf=source_pdf)

    if not chunks:
        return {
            "doc_id": doc_id,
            "source_pdf": source_pdf,
            "chunk_count": 0,
            "warning": "No text extracted",
        }

    model = _get_model()
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, show_progress_bar=False).tolist()

    collection = get_collection()
    _delete_doc_chunks(collection, doc_id)

    ids = [f"{doc_id}_{c['metadata']['chunk_index']}" for c in chunks]
    metadatas = [c["metadata"] for c in chunks]

    collection.add(ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas)

    return {"doc_id": doc_id, "source_pdf": source_pdf, "chunk_count": len(chunks)}


def save_and_ingest_upload(upload_path: Path, original_name: str) -> dict:
    dest = PDF_DIR / original_name
    dest.write_bytes(upload_path.read_bytes())
    return ingest_pdf(dest)
