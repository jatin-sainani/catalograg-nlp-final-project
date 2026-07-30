from sentence_transformers import CrossEncoder

from catalograg.retrieval.base import Retriever, SearchResult

DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class RerankingRetriever(Retriever):
    """Retrieve a wide candidate set from a base retriever, then rescore
    each query-document pair with a cross-encoder (Section 9). More accurate
    than a bi-encoder but too slow to run over the full corpus, hence the
    two-stage design."""

    def __init__(self, base_retriever: Retriever, candidate_k: int = 50, model_name: str = DEFAULT_RERANKER, model: CrossEncoder = None):
        self.base_retriever = base_retriever
        self.candidate_k = candidate_k
        self.model = model or CrossEncoder(model_name)

    def retrieve(self, query: str, k: int) -> list[SearchResult]:
        candidates = self.base_retriever.retrieve(query, self.candidate_k)
        if not candidates:
            return []
        pairs = [(query, c.text) for c in candidates]
        scores = self.model.predict(pairs)
        reranked = sorted(zip(candidates, scores), key=lambda pair: pair[1], reverse=True)[:k]
        return [
            SearchResult(chunk_id=c.chunk_id, product_id=c.product_id, score=float(s), text=c.text)
            for c, s in reranked
        ]
