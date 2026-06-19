# ScaDeep PDF RAG — Design Spec

**Date:** 2026-06-19  
**Updated:** 2026-06-19 (reranking)  
**Status:** Approved

## Goal

Build a fully local, context-only retrieval system over PDF documents. Users upload PDFs via a web UI, ask natural-language queries, and receive ranked text chunks with source metadata (PDF name, page number, similarity score). No LLM answer generation.

## Requirements

| Requirement | Decision |
|-------------|----------|
| Output | Top-k relevant chunks with source metadata |
| Runtime | Fully local — no API keys, works offline |
| Interface | Simple web UI (Gradio) |
| Corpus | Growing library — PDFs added over time |
| Ingestion | Upload in UI → save file → index immediately |
| LLM synthesis | Out of scope (v1) |

## Architecture

```
PDF upload → pymupdf4llm → token-aware chunks → embed → Chroma DB
Query → embed → similarity search → cross-encoder rerank → display chunks in Gradio
```

Four layers:

1. **UI** — Upload PDFs, run search, display ranked chunks
2. **Ingestion** — Extract text, chunk, embed, persist to Chroma
3. **Retrieval** — Embed query, similarity search, fetch candidate pool
4. **Reranking** — Cross-encoder rescores candidates; return final top-k

```mermaid
flowchart TB
    subgraph UI["Gradio Web UI (localhost:7860)"]
        UP[PDF Upload]
        Q[Search Box]
        RES[Results Panel]
    end

    subgraph Ingest["Ingestion Pipeline"]
        SAVE[Save to data/pdfs/]
        EXT[pymupdf4llm → markdown]
        CHK[Semantic Chunker]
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

## Project Structure

```
ScaDeep/
├── app.py                  # Gradio entry point
├── rag/
│   ├── __init__.py
│   ├── config.py           # paths, model name, chunk params
│   ├── chunker.py          # semantic chunking logic
│   ├── ingest.py           # PDF → chunks → Chroma
│   ├── retrieve.py         # query → candidates → top-k chunks
│   └── rerank.py           # cross-encoder reranking
├── tests/
│   ├── test_chunker.py
│   ├── test_ingest.py
│   ├── test_retrieve.py
│   └── test_rerank.py
├── data/
│   ├── pdfs/               # uploaded PDFs (persisted, gitignored)
│   └── chroma/             # vector index (persisted, gitignored)
├── docs/thoughts/          # design spec and implementation plan
│   ├── specs/pdf-rag-design.md
│   └── plans/pdf-rag.md
├── requirements.txt
├── README.md
├── AGENTS.md
└── .gitignore              # data/pdfs/, data/chroma/
```

## Ingestion Pipeline

### Step 1 — Save PDF

- Upload saved to `data/pdfs/{filename}.pdf`
- Document ID = filename stem without extension (e.g. `DeepBugTriage`)

### Step 2 — Extract Text

- Use `pymupdf4llm.to_markdown(path, page_chunks=True)`
- Preserve page number per extracted page

### Step 3 — Semantic Chunking

- Target ~512 tokens per chunk, ~50-token overlap
- Split on paragraph boundaries where possible
- Metadata per chunk:

```python
{
    "source_pdf": "DeepBugTriage.pdf",
    "page": 4,
    "chunk_index": 2,
    "doc_id": "DeepBugTriage"
}
```

### Step 4 — Embed and Store

- Embedding model: `all-MiniLM-L6-v2` (384-dim, CPU-friendly)
- Chroma collection name: `pdf_chunks`
- Distance metric: cosine
- Re-uploading same filename: delete existing chunks for that `doc_id`, then re-index

## Retrieval Pipeline

**Input:** query string, `top_k` (default 5)

**Process:**

1. Embed query with same model used at index time
2. Chroma cosine similarity search over a candidate pool of size `min(corpus_size, top_k × RERANK_CANDIDATE_MULTIPLIER)` (default multiplier: 4)
3. If `ENABLE_RERANKER` is true, rescore each query–chunk pair with a cross-encoder and sort by rerank score
4. Return top-k results

```python
[
    {
        "text": "...chunk content...",
        "source_pdf": "DeepBugTriage.pdf",
        "page": 4,
        "chunk_index": 2,
        "retrieval_score": 0.87,
        "rerank_score": 4.21,
        "score": 4.21,
    }
]
```

- `retrieval_score` = `1 - distance` for cosine distance in Chroma
- `rerank_score` = cross-encoder relevance score (when reranking enabled)
- `score` = final rank score shown to users (`rerank_score` when reranking is on, otherwise `retrieval_score`)

## Reranking

Added after initial v1 design to improve result ordering without changing the ingestion pipeline.

| Setting | Default | Description |
|---------|---------|-------------|
| `ENABLE_RERANKER` | `True` | Toggle second-stage reranking |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder model |
| `RERANK_CANDIDATE_MULTIPLIER` | `4` | Fetch `top_k × multiplier` embedding candidates before reranking |

**Why two stages:** bi-encoder retrieval (Chroma) is fast over the full corpus; cross-encoder reranking is slower but more accurate on a small candidate set.

**Behavior:**

- Single candidate: skip cross-encoder call; copy `retrieval_score` to `rerank_score`
- Reranking disabled: return first `top_k` embedding results; `score` = `retrieval_score`
- UI shows both rerank and retrieval scores when they differ

## Web UI Layout

- **Upload section:** File upload widget; status message after indexing (e.g. "Indexed DeepBugTriage.pdf — 23 chunks")
- **Search section:** Text input, Search button, Top-K slider (1–20, default 5)
- **Results section:** Formatted list showing score, source PDF, page, and chunk text

Launch: `python app.py` → `http://127.0.0.1:7860`

## Dependencies

```
gradio>=4.0
chromadb>=0.4
sentence-transformers>=2.2
pymupdf4llm
tiktoken
```

## Error Handling

| Scenario | Behavior |
|----------|----------|
| Non-PDF upload | Reject with clear error message |
| Scanned/image-only PDF | Extract available text; warn if empty |
| Duplicate filename | Replace file on disk, delete old chunks, re-index |
| Empty query | Disable search / show hint |
| No documents indexed | Show "Upload a PDF first" |
| First model download | One-time download on startup (~80MB embedding + reranker models) |
| Reranker disabled | Set `ENABLE_RERANKER = False` in `rag/config.py`; retrieval uses embedding scores only |

## Out of Scope (v1)

- LLM answer generation
- Hybrid / keyword search
- Multi-user authentication
- Cloud deployment
- OCR for scanned PDFs
- Library management tab (list/delete PDFs) — deferred to v2

## Success Criteria

1. Upload a PDF via UI → chunks appear in Chroma within seconds
2. Query returns relevant chunks from uploaded PDFs with correct page attribution
3. Uploading a second PDF adds to index without re-processing the first
4. Re-uploading same PDF replaces its chunks (no duplicates)
5. App runs fully offline after initial model download
6. Restarting app preserves index (Chroma persisted on disk)
7. Reranking improves ordering vs. embedding-only retrieval on multi-candidate queries
8. Disabling reranker (`ENABLE_RERANKER = False`) falls back to embedding-only top-k
