# ScaDeep — Agent Guide

This file orients AI coding agents working in the ScaDeep repository.

## What ScaDeep Is

ScaDeep is a **fully local PDF retrieval system**. It ingests PDFs, embeds text chunks into ChromaDB, and returns ranked passages for natural-language queries. It does **not** generate LLM answers in v1 — retrieval only.

Read [`README.md`](README.md) for user-facing setup and usage. Read [`docs/thoughts/specs/pdf-rag-design.md`](docs/thoughts/specs/pdf-rag-design.md) for design intent and [`docs/thoughts/plans/pdf-rag.md`](docs/thoughts/plans/pdf-rag.md) for the implementation plan.

## Repository Map

| Path | Role |
|------|------|
| `app.py` | Gradio UI — upload + search wiring only; keep thin |
| `rag/config.py` | Single source of truth for paths, models, chunk/retrieval constants |
| `rag/chunker.py` | Token-aware paragraph chunking (`tiktoken`) |
| `rag/ingest.py` | PDF extract → chunk → embed → Chroma upsert |
| `rag/retrieve.py` | Query embed → Chroma search → optional rerank → format |
| `rag/rerank.py` | Cross-encoder reranking (`CrossEncoder`) |
| `tests/` | Unit/integration tests; mock heavy models where possible |
| `data/pdfs/` | Stored uploads (gitignored) |
| `data/chroma/` | Persistent vector index (gitignored) |

## Architecture (Current)

```
Ingest:  PDF → pymupdf4llm → chunker → SentenceTransformer embed → Chroma
Retrieve: query → embed → Chroma cosine search → CrossEncoder rerank → top-k
```

Retrieval is two-stage when `ENABLE_RERANKER = True` in `rag/config.py`:

1. Fetch `min(corpus_size, top_k * RERANK_CANDIDATE_MULTIPLIER)` candidates by embedding similarity.
2. Rerank with `cross-encoder/ms-marco-MiniLM-L-6-v2`; final `score` is the rerank score.

## Conventions

- **Config lives in `rag/config.py`** — do not scatter magic numbers across modules.
- **Lazy-load models** — follow the `_get_model()` / `_get_reranker()` singleton pattern in `ingest.py` and `rerank.py`.
- **Doc identity** — `doc_id = pdf_path.stem`; re-ingest deletes existing chunks for that `doc_id` before adding new ones.
- **Chunk metadata** — every chunk must include `doc_id`, `source_pdf`, `page`, `chunk_index`.
- **Result dict shape** — retrieval returns `text`, `source_pdf`, `page`, `chunk_index`, `retrieval_score`, and when reranking is on also `rerank_score` and `score` (final rank score).
- **UI stays in Gradio** — business logic belongs in `rag/`, not `app.py`.
- **Local-only** — no API keys, no cloud calls, no LLM synthesis in v1.

## Common Tasks

### Run the app

```bash
source .venv/bin/activate
python app.py
```

Serves at `http://127.0.0.1:7860`.

### Run tests

```bash
pytest
```

First run may download embedding/reranker weights. Prefer mocking `_get_reranker` and similar loaders in unit tests (see `tests/test_rerank.py`).

### Add or change retrieval behavior

1. Update logic in `rag/retrieve.py` and/or `rag/rerank.py`.
2. Expose toggles/constants in `rag/config.py`.
3. Update `format_results_for_ui()` if result fields change.
4. Add tests under `tests/`.

### Change chunking

Edit `rag/chunker.py` and `CHUNK_SIZE_TOKENS` / `CHUNK_OVERLAP_TOKENS` in config. Re-ingest affected PDFs to rebuild the index.

## Out of Scope (Do Not Add Without Explicit Request)

- LLM answer generation / chat UI
- Hybrid or BM25 keyword search
- Auth, multi-tenancy, or cloud deployment
- OCR for scanned PDFs
- PDF library management UI (list/delete) — deferred to v2

## Pitfalls

- **`data/` is gitignored** — tests should not assume pre-existing indexed PDFs unless they create fixtures.
- **Re-upload replaces chunks** — same filename overwrites disk file and Chroma entries for that `doc_id`.
- **Reranker vs retrieval scores differ in scale** — UI shows both when reranking; do not compare them directly.
- **Keep diffs minimal** — match existing style; avoid over-abstracting one-off helpers.

## Verification Checklist

Before marking work complete:

- [ ] `pytest` passes
- [ ] New config knobs added to `rag/config.py` only
- [ ] README and/or design spec updated if behavior changed materially
