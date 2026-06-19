# ScaDeep PDF RAG Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a fully local PDF context-retrieval system with Gradio UI — upload PDFs, search by query, get ranked chunks with source metadata.

**Architecture:** pymupdf4llm extracts PDF text → token-aware chunker splits into ~512-token chunks → sentence-transformers embeds → Chroma persists vectors → query embed + similarity search → cross-encoder rerank → Gradio UI displays ranked chunks.

**Tech Stack:** Python 3.13, Gradio, ChromaDB, sentence-transformers, pymupdf4llm, tiktoken

**Spec:** [`docs/thoughts/specs/pdf-rag-design.md`](../specs/pdf-rag-design.md) — source of truth for current architecture (including reranking).

---

## File Map

| File | Responsibility |
|------|----------------|
| `rag/config.py` | Paths, embedding/reranker models, chunk and retrieval constants |
| `rag/chunker.py` | Split page markdown into token-sized chunks with metadata |
| `rag/ingest.py` | PDF extraction, chunking, embedding, Chroma upsert/delete |
| `rag/retrieve.py` | Query embedding, similarity search, optional rerank, result formatting |
| `rag/rerank.py` | Cross-encoder reranking of retrieval candidates |
| `app.py` | Gradio UI wiring upload + search |
| `tests/test_chunker.py` | Unit tests for chunking logic |
| `tests/test_ingest.py` | Integration test for ingest pipeline |
| `tests/test_retrieve.py` | Integration test for retrieval |
| `tests/test_rerank.py` | Unit tests for reranking |
| `requirements.txt` | Pinned dependencies |
| `.gitignore` | Ignore `data/`, `.venv/` |

---

### Task 1: Project scaffolding and config

**Files:**
- Create: `rag/__init__.py`
- Create: `rag/config.py`
- Create: `requirements.txt`
- Create: `.gitignore`
- Create: `data/pdfs/.gitkeep`
- Create: `data/chroma/.gitkeep`

- [ ] **Step 1: Create `rag/config.py`**

```python
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
PDF_DIR = DATA_DIR / "pdfs"
CHROMA_DIR = DATA_DIR / "chroma"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
CHROMA_COLLECTION = "pdf_chunks"
CHUNK_SIZE_TOKENS = 512
CHUNK_OVERLAP_TOKENS = 50
DEFAULT_TOP_K = 5

PDF_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)
```

- [ ] **Step 2: Create `requirements.txt`**

```
gradio>=4.0
chromadb>=0.4
sentence-transformers>=2.2
pymupdf4llm
tiktoken
pytest>=8.0
```

- [ ] **Step 3: Create `.gitignore`**

```
.venv/
data/pdfs/*
!data/pdfs/.gitkeep
data/chroma/*
!data/chroma/.gitkeep
__pycache__/
*.pyc
.DS_Store
```

- [ ] **Step 4: Install dependencies**

Run: `cd /Users/vijayvyawhare/ScaDeep && source .venv/bin/activate && pip install -r requirements.txt`
Expected: All packages install without error

---

### Task 2: Semantic chunker

**Files:**
- Create: `rag/chunker.py`
- Create: `tests/test_chunker.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_chunker.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /Users/vijayvyawhare/ScaDeep && source .venv/bin/activate && pytest tests/test_chunker.py -v`
Expected: FAIL — `ModuleNotFoundError: rag.chunker`

- [ ] **Step 3: Implement `rag/chunker.py`**

```python
import tiktoken
from rag.config import CHUNK_SIZE_TOKENS, CHUNK_OVERLAP_TOKENS

_encoding = tiktoken.get_encoding("cl100k_base")


def _count_tokens(text: str) -> int:
    return len(_encoding.encode(text))


def _split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paragraphs:
        return []

    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        candidate = f"{current}\n\n{para}".strip() if current else para
        if _count_tokens(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            if _count_tokens(para) <= chunk_size:
                current = para
            else:
                tokens = _encoding.encode(para)
                start = 0
                while start < len(tokens):
                    end = start + chunk_size
                    chunks.append(_encoding.decode(tokens[start:end]))
                    start += chunk_size - overlap
                current = ""
    if current:
        chunks.append(current)
    return chunks


def chunk_pages(
    pages: list[dict],
    doc_id: str,
    source_pdf: str,
    chunk_size: int = CHUNK_SIZE_TOKENS,
    overlap: int = CHUNK_OVERLAP_TOKENS,
) -> list[dict]:
    results: list[dict] = []
    chunk_index = 0
    for page in pages:
        text = page["text"]
        page_num = page.get("metadata", {}).get("page", page.get("page", 0))
        for piece in _split_text(text, chunk_size, overlap):
            results.append({
                "text": piece,
                "metadata": {
                    "doc_id": doc_id,
                    "source_pdf": source_pdf,
                    "page": page_num,
                    "chunk_index": chunk_index,
                },
            })
            chunk_index += 1
    return results
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_chunker.py -v`
Expected: PASS (2 tests)

---

### Task 3: Ingestion pipeline

**Files:**
- Create: `rag/ingest.py`
- Create: `tests/test_ingest.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_ingest.py
import shutil
from pathlib import Path
import pytest
from rag.config import PDF_DIR, CHROMA_DIR
from rag.ingest import ingest_pdf, get_collection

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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_ingest.py -v`
Expected: FAIL — `ModuleNotFoundError: rag.ingest`

- [ ] **Step 3: Implement `rag/ingest.py`**

```python
from pathlib import Path
import pymupdf4llm
import chromadb
from sentence_transformers import SentenceTransformer

from rag.config import (
    PDF_DIR, CHROMA_DIR, EMBEDDING_MODEL, CHROMA_COLLECTION,
)
from rag.chunker import chunk_pages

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
        return {"doc_id": doc_id, "source_pdf": source_pdf, "chunk_count": 0, "warning": "No text extracted"}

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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_ingest.py -v`
Expected: PASS (2 tests, may take ~30s for model load on first run)

---

### Task 4: Retrieval pipeline

**Files:**
- Create: `rag/retrieve.py`
- Create: `tests/test_retrieve.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_retrieve.py
import shutil
from pathlib import Path
import pytest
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
    monkeypatch.setattr("rag.retrieve.CHROMA_DIR", chroma_dir)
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
    assert results[0]["score"] > 0

def test_search_empty_index_returns_empty():
    results = search("anything", top_k=5)
    assert results == []
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_retrieve.py -v`
Expected: FAIL — `ModuleNotFoundError: rag.retrieve`

- [ ] **Step 3: Implement `rag/retrieve.py`**

```python
from rag.config import DEFAULT_TOP_K, EMBEDDING_MODEL, CHROMA_COLLECTION, CHROMA_DIR
from rag.ingest import _get_model, get_collection


def search(query: str, top_k: int = DEFAULT_TOP_K) -> list[dict]:
    query = query.strip()
    if not query:
        return []

    collection = get_collection()
    if collection.count() == 0:
        return []

    model = _get_model()
    query_embedding = model.encode([query], show_progress_bar=False).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    formatted = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        formatted.append({
            "text": doc,
            "source_pdf": meta["source_pdf"],
            "page": meta["page"],
            "chunk_index": meta["chunk_index"],
            "score": round(1 - dist, 4),
        })
    return formatted


def format_results_for_ui(results: list[dict]) -> str:
    if not results:
        return "No results found. Upload a PDF and try again."
    parts = []
    for i, r in enumerate(results, 1):
        parts.append(
            f"--- Result {i} (score: {r['score']}) ---\n"
            f"Source: {r['source_pdf']} | Page {r['page']}\n\n"
            f"{r['text']}\n"
        )
    return "\n".join(parts)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_retrieve.py -v`
Expected: PASS (2 tests)

---

### Task 5: Gradio web UI

**Files:**
- Create: `app.py`

- [ ] **Step 1: Implement `app.py`**

```python
import tempfile
from pathlib import Path
import gradio as gr

from rag.ingest import save_and_ingest_upload
from rag.retrieve import search, format_results_for_ui
from rag.config import DEFAULT_TOP_K


def handle_upload(file):
    if file is None:
        return "No file selected."
    upload_path = Path(file.name if hasattr(file, "name") else file)
    original_name = upload_path.name
    if not original_name.lower().endswith(".pdf"):
        return "Error: Only PDF files are supported."
    try:
        result = save_and_ingest_upload(upload_path, original_name)
        if result.get("warning"):
            return f"Warning: {result['warning']} — {result['source_pdf']}"
        return f"Indexed {result['source_pdf']} — {result['chunk_count']} chunks"
    except Exception as e:
        return f"Error indexing PDF: {e}"


def handle_search(query, top_k):
    if not query or not query.strip():
        return "Enter a search query."
    results = search(query.strip(), top_k=int(top_k))
    return format_results_for_ui(results)


with gr.Blocks(title="ScaDeep PDF RAG") as demo:
    gr.Markdown("# ScaDeep PDF RAG\nUpload PDFs and search for relevant context.")

    with gr.Row():
        upload = gr.File(label="Upload PDF", file_types=[".pdf"])
        upload_status = gr.Textbox(label="Index Status", interactive=False)

    upload.change(fn=handle_upload, inputs=upload, outputs=upload_status)

    with gr.Row():
        query = gr.Textbox(label="Search Query", placeholder="What is DBRNN-A?")
        top_k = gr.Slider(minimum=1, maximum=20, value=DEFAULT_TOP_K, step=1, label="Top-K")

    search_btn = gr.Button("Search", variant="primary")
    results = gr.Textbox(label="Results", lines=20, interactive=False)

    search_btn.click(fn=handle_search, inputs=[query, top_k], outputs=results)
    query.submit(fn=handle_search, inputs=[query, top_k], outputs=results)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)
```

- [ ] **Step 2: Manual smoke test**

Run: `cd /Users/vijayvyawhare/ScaDeep && source .venv/bin/activate && python app.py`
Expected: Gradio launches at http://127.0.0.1:7860

Manual checks:
1. Upload `DeepBugTriage.pdf` → status shows chunk count
2. Search "What is DBRNN-A?" → results with page numbers and scores
3. Restart app → search still works (persistent Chroma index)

---

### Task 6: Full test suite and cleanup

**Files:**
- Modify: none (verification only)

- [ ] **Step 1: Run full test suite**

Run: `cd /Users/vijayvyawhare/ScaDeep && source .venv/bin/activate && pytest tests/ -v`
Expected: All tests PASS

- [ ] **Step 2: Verify .gitignore excludes data**

Run: `git status`
Expected: `data/pdfs/` and `data/chroma/` contents not tracked (only `.gitkeep` if added)

---

## Spec Coverage Checklist

| Spec requirement | Task |
|-----------------|------|
| PDF upload via UI | Task 5 |
| Save to data/pdfs/ | Task 3 (`save_and_ingest_upload`) |
| pymupdf4llm extraction | Task 3 (`_extract_pages`) |
| Semantic chunking ~512 tokens | Task 2 |
| Chunk metadata (pdf, page, doc_id) | Task 2 |
| Local embeddings | Task 3 (`SentenceTransformer`) |
| Chroma persistence | Task 3 |
| Re-upload replaces chunks | Task 3 (`_delete_doc_chunks`) + test |
| Query → top-k results | Task 4 |
| Score + source in results | Task 4 |
| Error: non-PDF | Task 5 |
| Error: empty query | Task 4 + Task 5 |
| Error: empty index | Task 4 |
| Offline after model download | Task 3 (local model) |
| Persist index across restarts | Task 3 (PersistentClient) |
