# ScaDeep

**ScaDeep** is a fully local retrieval-augmented generation (RAG) system for PDF documents. Upload PDFs through a web UI, search with natural-language queries, and get ranked text chunks with source metadata — no API keys, no cloud, no LLM answer synthesis.

ScaDeep focuses on **context retrieval**: it finds and ranks the most relevant passages from your document library so you (or a downstream LLM) can use them as grounded context.

## Features

- **Fully local** — runs on your machine; works offline after the first model download
- **PDF ingestion** — upload one or more PDFs; indexing happens immediately
- **Semantic search** — `all-MiniLM-L6-v2` embeddings with ChromaDB cosine similarity
- **Cross-encoder reranking** — optional second-stage rerank with `ms-marco-MiniLM-L-6-v2` for better result ordering
- **Source attribution** — every result includes PDF name, page number, and relevance score
- **Persistent index** — PDFs and vector store survive app restarts
- **Growing corpus** — add documents over time; re-uploading a file replaces its chunks

## Architecture

```
PDF upload → pymupdf4llm → token-aware chunker → embed → Chroma DB
Query      → embed → similarity search → rerank (optional) → ranked chunks
```

```mermaid
flowchart TB
    subgraph UI["Gradio Web UI (127.0.0.1:7860)"]
        UP[PDF Upload]
        Q[Search Box]
        RES[Results Panel]
    end

    subgraph Ingest["Ingestion Pipeline"]
        SAVE[Save to data/pdfs/]
        EXT[pymupdf4llm → markdown]
        CHK[Token-aware Chunker]
        EMB1[Embed chunks]
    end

    subgraph Store["Persistent Storage"]
        PDFS[(data/pdfs/)]
        CHROMA[(data/chroma/)]
    end

    subgraph Query["Retrieval Pipeline"]
        EMB2[Embed query]
        SEARCH[Chroma similarity search]
        RERANK[Cross-encoder rerank]
        FMT[Format results]
    end

    UP --> SAVE --> PDFS
    SAVE --> EXT --> CHK --> EMB1 --> CHROMA
    Q --> EMB2 --> SEARCH
    CHROMA --> SEARCH --> RERANK --> FMT --> RES
```

## Quick Start

### Prerequisites

- Python 3.13+ (tested with 3.13)
- ~500 MB disk for embedding + reranker models (downloaded once on first run)

### Install

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Run the UI

```bash
python app.py
```

Open [http://127.0.0.1:7860](http://127.0.0.1:7860).

1. Upload one or more PDF files.
2. Enter a natural-language query.
3. Adjust **Top-K** (1–20, default 5) and click **Search**.

## Project Structure

```
ScaDeep/
├── app.py                  # Gradio web UI entry point
├── rag/
│   ├── config.py           # Paths, models, chunk and retrieval settings
│   ├── chunker.py          # Token-aware paragraph chunking
│   ├── ingest.py           # PDF extraction, embedding, Chroma upsert
│   ├── retrieve.py         # Query search and result formatting
│   └── rerank.py           # Cross-encoder reranking
├── tests/
│   ├── test_chunker.py
│   ├── test_ingest.py
│   ├── test_retrieve.py
│   └── test_rerank.py
├── data/
│   ├── pdfs/               # Uploaded PDFs (gitignored)
│   └── chroma/             # Vector index (gitignored)
├── docs/thoughts/          # Design spec and implementation plan
│   ├── specs/pdf-rag-design.md
│   └── plans/pdf-rag.md
├── requirements.txt
├── README.md
└── AGENTS.md
```

## How It Works

### Ingestion

1. **Save** — uploaded PDF is written to `data/pdfs/{filename}.pdf`
2. **Extract** — `pymupdf4llm` converts each page to markdown with page metadata
3. **Chunk** — text is split into ~512-token chunks with ~50-token overlap, preferring paragraph boundaries (`tiktoken`, `cl100k_base` encoding)
4. **Embed** — chunks are encoded with `all-MiniLM-L6-v2` (384 dimensions)
5. **Store** — vectors, text, and metadata are upserted into Chroma collection `pdf_chunks`

Re-uploading a PDF with the same filename deletes existing chunks for that `doc_id` and re-indexes.

Each chunk carries metadata:

```python
{
    "doc_id": "DeepBugTriage",
    "source_pdf": "DeepBugTriage.pdf",
    "page": 4,
    "chunk_index": 2,
}
```

### Retrieval

1. Embed the query with the same embedding model used at index time
2. Fetch `top_k × 4` candidates via Chroma cosine similarity (capped by corpus size)
3. If reranking is enabled, score query–chunk pairs with a cross-encoder and return the top `k`
4. Format results with scores, source PDF, page number, and chunk text

Result shape:

```python
{
    "text": "...chunk content...",
    "source_pdf": "DeepBugTriage.pdf",
    "page": 4,
    "chunk_index": 2,
    "retrieval_score": 0.87,
    "rerank_score": 4.21,   # when reranker is enabled
    "score": 4.21,
}
```

When reranking is on, `score` reflects the rerank score. The UI shows both rerank and retrieval scores when they differ.

### Programmatic API

```python
from pathlib import Path
from rag.ingest import ingest_pdf, save_and_ingest_upload
from rag.retrieve import search, format_results_for_ui

# Index a PDF already on disk
result = ingest_pdf(Path("data/pdfs/my-paper.pdf"))
print(result)  # {"doc_id": "...", "source_pdf": "...", "chunk_count": 23}

# Search
hits = search("What is DBRNN-A?", top_k=5)
print(format_results_for_ui(hits))
```

## Configuration

All tunables live in `rag/config.py`:

| Setting | Default | Description |
|---------|---------|-------------|
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence-transformer for indexing and query embedding |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder for second-stage ranking |
| `ENABLE_RERANKER` | `True` | Toggle reranking on/off |
| `RERANK_CANDIDATE_MULTIPLIER` | `4` | Fetch `top_k × multiplier` candidates before reranking |
| `CHUNK_SIZE_TOKENS` | `512` | Target chunk size |
| `CHUNK_OVERLAP_TOKENS` | `50` | Overlap between consecutive chunks |
| `DEFAULT_TOP_K` | `5` | Default number of results |
| `CHROMA_COLLECTION` | `pdf_chunks` | Chroma collection name |

Paths:

- `data/pdfs/` — stored PDF files
- `data/chroma/` — persistent Chroma vector store

## Testing

```bash
pytest
```

Tests cover chunking, ingestion, retrieval, and reranking. First run may download models and take longer.

## Error Handling

| Scenario | Behavior |
|----------|----------|
| Non-PDF upload | Rejected with an error message |
| Scanned/image-only PDF | Indexes whatever text is extractable; warns if empty |
| Duplicate filename | Replaces file on disk and re-indexes (no duplicate chunks) |
| Empty query | UI prompts to enter a query |
| Empty index | Search returns "Upload a PDF and try again" |
| First startup | One-time model download (~80 MB embedding model + reranker) |

## Out of Scope (v1)

- LLM answer generation / chat
- Hybrid or keyword search
- Multi-user authentication
- Cloud deployment
- OCR for scanned PDFs
- Library management UI (list/delete indexed PDFs)

## Tech Stack

- **Python 3.13**
- **Gradio** — web UI
- **ChromaDB** — local vector store
- **sentence-transformers** — embeddings and cross-encoder reranking
- **pymupdf4llm** — PDF text extraction
- **tiktoken** — token counting for chunking
- **pytest** — tests

## Further Reading

- Agent guide: [`AGENTS.md`](AGENTS.md) — conventions and pitfalls for AI coding agents
- Design spec: [`docs/thoughts/specs/pdf-rag-design.md`](docs/thoughts/specs/pdf-rag-design.md)
- Implementation plan: [`docs/thoughts/plans/pdf-rag.md`](docs/thoughts/plans/pdf-rag.md)

## License

Internal project — add a license file if you plan to open-source ScaDeep.
