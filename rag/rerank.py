from __future__ import annotations

from sentence_transformers import CrossEncoder

from rag.config import RERANKER_MODEL

_reranker: CrossEncoder | None = None


def _get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(RERANKER_MODEL)
    return _reranker


def rerank(query: str, candidates: list[dict], top_k: int) -> list[dict]:
    if not candidates:
        return []

    if len(candidates) == 1:
        item = candidates[0].copy()
        item["rerank_score"] = item["retrieval_score"]
        item["score"] = item["rerank_score"]
        return [item]

    reranker = _get_reranker()
    pairs = [[query, c["text"]] for c in candidates]
    scores = reranker.predict(pairs, show_progress_bar=False)

    ranked = []
    for candidate, rerank_score in zip(candidates, scores):
        item = candidate.copy()
        item["rerank_score"] = round(float(rerank_score), 4)
        item["score"] = item["rerank_score"]
        ranked.append(item)

    ranked.sort(key=lambda x: x["rerank_score"], reverse=True)
    return ranked[:top_k]
