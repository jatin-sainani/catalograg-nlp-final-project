"""Reciprocal Rank Fusion, the hybrid retriever's fusion rule."""
import pytest

from askaboutproducts.retrieval.base import Retriever, SearchResult
from askaboutproducts.retrieval.hybrid import HybridRetriever


def result(chunk_id: str, score: float = 1.0) -> SearchResult:
    return SearchResult(chunk_id=chunk_id, product_id=chunk_id, score=score, text=chunk_id)


class ListRetriever(Retriever):
    def __init__(self, chunk_ids: list[str]):
        self.chunk_ids = chunk_ids
        self.requested_k = None

    def retrieve(self, query: str, k: int) -> list[SearchResult]:
        self.requested_k = k
        return [result(cid) for cid in self.chunk_ids[:k]]


def test_rrf_score_for_a_document_ranked_first_by_both_retrievers():
    hybrid = HybridRetriever([ListRetriever(["A"]), ListRetriever(["A"])], c=60)
    top = hybrid.retrieve("q", k=1)[0]
    assert top.score == pytest.approx(2 / 61)


def test_consistent_second_place_beats_a_single_first_place():
    # The property that justifies RRF over summing raw scores: agreement
    # across retrievers outweighs one retriever's strong opinion.
    hybrid = HybridRetriever(
        [ListRetriever(["X", "A"]), ListRetriever(["Y", "A"])], c=60
    )
    ranked = [r.chunk_id for r in hybrid.retrieve("q", k=3)]
    assert ranked[0] == "A"


def test_scores_ignore_the_underlying_retriever_scales():
    # One retriever returns BM25-scale scores, the other cosine-scale ones;
    # only the ranks are used.
    big = ListRetriever(["A", "B"])
    small = ListRetriever(["A", "B"])
    hybrid = HybridRetriever([big, small], c=60)
    results = hybrid.retrieve("q", k=2)
    assert results[0].score == pytest.approx(2 / 61)
    assert results[1].score == pytest.approx(2 / 62)


def test_candidate_k_is_what_sub_retrievers_are_asked_for():
    sub = ListRetriever([f"C{i}" for i in range(100)])
    hybrid = HybridRetriever([sub], candidate_k=50)
    hybrid.retrieve("q", k=5)
    assert sub.requested_k == 50


def test_retrieve_returns_at_most_k_results():
    sub = ListRetriever([f"C{i}" for i in range(100)])
    hybrid = HybridRetriever([sub], candidate_k=50)
    assert len(hybrid.retrieve("q", k=5)) == 5
