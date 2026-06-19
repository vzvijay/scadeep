from rag.config import DEFAULT_TOP_K, ENABLE_RERANKER, RERANK_CANDIDATE_MULTIPLIER
from rag.ingest import _get_model, get_collection
from rag.rerank import rerank


def search(query: str, top_k: int = DEFAULT_TOP_K) -> list[dict]:
    query = query.strip()
    if not query:
        return []

    collection = get_collection()
    if collection.count() == 0:
        return []

    model = _get_model()
    query_embedding = model.encode([query], show_progress_bar=False).tolist()

    candidate_count = min(
        collection.count(),
        max(top_k, top_k * RERANK_CANDIDATE_MULTIPLIER),
    )

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=candidate_count,
        include=["documents", "metadatas", "distances"],
    )

    candidates = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        retrieval_score = round(1 - dist, 4)
        candidates.append({
            "text": doc,
            "source_pdf": meta["source_pdf"],
            "page": meta["page"],
            "chunk_index": meta["chunk_index"],
            "retrieval_score": retrieval_score,
            "score": retrieval_score,
        })

    if ENABLE_RERANKER:
        return rerank(query, candidates, top_k)

    return candidates[:top_k]


def format_results_for_ui(results: list[dict]) -> str:
    if not results:
        return "No results found. Upload a PDF and try again."
    parts = []
    for i, r in enumerate(results, 1):
        if "rerank_score" in r and r["rerank_score"] != r.get("retrieval_score"):
            score_line = (
                f"rerank: {r['rerank_score']} | retrieval: {r['retrieval_score']}"
            )
        elif "rerank_score" in r:
            score_line = f"rerank: {r['rerank_score']}"
        else:
            score_line = f"score: {r['score']}"
        parts.append(
            f"--- Result {i} ({score_line}) ---\n"
            f"Source: {r['source_pdf']} | Page {r['page']}\n\n"
            f"{r['text']}\n"
        )
    return "\n".join(parts)
