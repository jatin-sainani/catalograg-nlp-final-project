import json
import pickle
import re

from rank_bm25 import BM25Okapi

from askaboutproducts.data.schema import ChunkRecord
from askaboutproducts.retrieval.base import Retriever, SearchResult

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def load_chunks(jsonl_path: str) -> list[ChunkRecord]:
    chunks = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            chunks.append(ChunkRecord(**json.loads(line)))
    return chunks


class BM25Retriever(Retriever):
    def __init__(self, chunks: list[ChunkRecord], k1: float = 1.2, b: float = 0.6):
        self.chunks = chunks
        self._tokenized = [tokenize(c.text) for c in chunks]
        self.k1 = k1
        self.b = b
        self.bm25 = BM25Okapi(self._tokenized, k1=k1, b=b)

    @classmethod
    def from_jsonl(cls, jsonl_path: str, k1: float = 1.2, b: float = 0.6) -> "BM25Retriever":
        return cls(load_chunks(jsonl_path), k1=k1, b=b)

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump({"chunks": self.chunks, "k1": self.k1, "b": self.b}, f)

    @classmethod
    def load(cls, path: str) -> "BM25Retriever":
        with open(path, "rb") as f:
            state = pickle.load(f)
        return cls(state["chunks"], k1=state["k1"], b=state["b"])

    def retrieve(self, query: str, k: int) -> list[SearchResult]:
        scores = self.bm25.get_scores(tokenize(query))
        ranked_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [
            SearchResult(
                chunk_id=self.chunks[i].chunk_id,
                product_id=self.chunks[i].product_id,
                score=float(scores[i]),
                text=self.chunks[i].text,
            )
            for i in ranked_idx
        ]
