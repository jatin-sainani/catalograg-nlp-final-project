from catalograg.retrieval.base import Retriever, SearchResult


class HybridRetriever(Retriever):
    """Reciprocal Rank Fusion of two or more retrievers (Section 8). RRF is
    used instead of summing raw scores because BM25 and cosine-similarity
    scores live on incomparable scales."""

    def __init__(self, retrievers: list[Retriever], candidate_k: int = 50, c: int = 60):
        self.retrievers = retrievers
        self.candidate_k = candidate_k
        self.c = c

    def retrieve(self, query: str, k: int) -> list[SearchResult]:
        rrf_scores: dict[str, float] = {}
        best_result: dict[str, SearchResult] = {}

        for retriever in self.retrievers:
            candidates = retriever.retrieve(query, self.candidate_k)
            for rank, result in enumerate(candidates, start=1):
                rrf_scores[result.chunk_id] = rrf_scores.get(result.chunk_id, 0.0) + 1.0 / (self.c + rank)
                if result.chunk_id not in best_result:
                    best_result[result.chunk_id] = result

        ranked_ids = sorted(rrf_scores, key=lambda cid: rrf_scores[cid], reverse=True)[:k]
        return [
            SearchResult(
                chunk_id=cid,
                product_id=best_result[cid].product_id,
                score=rrf_scores[cid],
                text=best_result[cid].text,
            )
            for cid in ranked_ids
        ]
