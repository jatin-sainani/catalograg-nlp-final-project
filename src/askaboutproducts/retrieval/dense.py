import json
import pickle

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from askaboutproducts.data.schema import ChunkRecord
from askaboutproducts.retrieval.base import Retriever, SearchResult
from askaboutproducts.retrieval.bm25 import load_chunks

# Document/model-specific prefix requirements. BGE expects a query-side
# instruction prefix and MiniLM expects none. Get this wrong and retrieval
# quality silently degrades.
EMBEDDING_MODELS = {
    "minilm": {
        "name": "sentence-transformers/all-MiniLM-L6-v2",
        "query_prefix": "",
        "doc_prefix": "",
        "dim": 384,
    },
    "bge-small": {
        "name": "BAAI/bge-small-en-v1.5",
        "query_prefix": "Represent this sentence for searching relevant passages: ",
        "doc_prefix": "",
        "dim": 384,
    },
}


class DenseRetriever(Retriever):
    def __init__(self, chunks: list[ChunkRecord], model_key: str = "minilm", index: faiss.Index = None, model: SentenceTransformer = None):
        self.chunks = chunks
        self.model_key = model_key
        self.config = EMBEDDING_MODELS[model_key]
        self.model = model or SentenceTransformer(self.config["name"])
        self.index = index

    def build_index(self, batch_size: int = 64) -> None:
        texts = [self.config["doc_prefix"] + c.text for c in self.chunks]
        embeddings = self.model.encode(
            texts, batch_size=batch_size, show_progress_bar=True, convert_to_numpy=True
        )
        faiss.normalize_L2(embeddings)
        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)
        self.index = index

    def save(self, index_path: str, meta_path: str) -> None:
        faiss.write_index(self.index, index_path)
        with open(meta_path, "wb") as f:
            pickle.dump({"chunks": self.chunks, "model_key": self.model_key}, f)

    @classmethod
    def load(cls, index_path: str, meta_path: str) -> "DenseRetriever":
        with open(meta_path, "rb") as f:
            meta = pickle.load(f)
        index = faiss.read_index(index_path)
        return cls(meta["chunks"], model_key=meta["model_key"], index=index)

    @classmethod
    def from_jsonl(cls, jsonl_path: str, model_key: str = "minilm") -> "DenseRetriever":
        retriever = cls(load_chunks(jsonl_path), model_key=model_key)
        retriever.build_index()
        return retriever

    def retrieve(self, query: str, k: int) -> list[SearchResult]:
        query_text = self.config["query_prefix"] + query
        embedding = self.model.encode([query_text], convert_to_numpy=True)
        faiss.normalize_L2(embedding)
        scores, idx = self.index.search(embedding, k)
        results = []
        for score, i in zip(scores[0], idx[0]):
            if i == -1:
                continue
            chunk = self.chunks[i]
            results.append(
                SearchResult(chunk_id=chunk.chunk_id, product_id=chunk.product_id, score=float(score), text=chunk.text)
            )
        return results
