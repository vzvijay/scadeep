from unittest.mock import MagicMock, patch

from rag.rerank import rerank


def test_rerank_reorders_by_cross_encoder_score():
    candidates = [
        {"text": "chunk a", "retrieval_score": 0.9, "source_pdf": "x.pdf", "page": 1},
        {"text": "chunk b", "retrieval_score": 0.8, "source_pdf": "x.pdf", "page": 2},
        {"text": "chunk c", "retrieval_score": 0.7, "source_pdf": "x.pdf", "page": 3},
    ]
    mock_reranker = MagicMock()
    mock_reranker.predict.return_value = [0.2, 0.95, 0.5]

    with patch("rag.rerank._get_reranker", return_value=mock_reranker):
        results = rerank("query", candidates, top_k=2)

    assert len(results) == 2
    assert results[0]["text"] == "chunk b"
    assert results[0]["rerank_score"] == 0.95
    assert results[0]["retrieval_score"] == 0.8
    assert results[1]["text"] == "chunk c"


def test_rerank_single_candidate():
    candidates = [
        {"text": "only chunk", "retrieval_score": 0.75, "source_pdf": "x.pdf", "page": 1},
    ]
    results = rerank("query", candidates, top_k=1)
    assert len(results) == 1
    assert results[0]["rerank_score"] == 0.75
    assert results[0]["score"] == 0.75
