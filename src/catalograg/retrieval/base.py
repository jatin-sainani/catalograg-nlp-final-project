from abc import ABC, abstractmethod

from pydantic import BaseModel


class SearchResult(BaseModel):
    chunk_id: str
    product_id: str
    score: float
    text: str


class Retriever(ABC):
    @abstractmethod
    def retrieve(self, query: str, k: int) -> list[SearchResult]:
        ...


def dedupe_by_product(results: list[SearchResult]) -> list[SearchResult]:
    """Collapse chunk-level results to the best-scoring chunk per product,
    for product-level Recall@k when the underlying chunking is field-based."""
    best: dict[str, SearchResult] = {}
    for r in results:
        current = best.get(r.product_id)
        if current is None or r.score > current.score:
            best[r.product_id] = r
    return sorted(best.values(), key=lambda r: r.score, reverse=True)
