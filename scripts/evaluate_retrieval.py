"""Runs one retrieval configuration against the locked QA set and reports
Recall@1/3/5/10/20 + MRR.

Results are written to data/qa/results/<config name>.csv, so re-running a
config regenerates the same file the reported tables were built from.

Usage:
    python scripts/evaluate_retrieval.py --config configs/experiments/stage2_hybrid_bge.json
"""
import argparse
import csv
import json
import sys
from pathlib import Path

FAISS_DIR = Path(__file__).resolve().parents[1] / "indexes" / "faiss"

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from askaboutproducts.data.schema import QARecord
from askaboutproducts.evaluation.retrieval import evaluate_retriever
from askaboutproducts.retrieval.bm25 import BM25Retriever
from askaboutproducts.retrieval.dense import DenseRetriever
from askaboutproducts.retrieval.hybrid import HybridRetriever
from askaboutproducts.retrieval.reranker import RerankingRetriever

CHUNK_PATHS = {
    "whole": "data/processed/corpus_whole.jsonl",
    "field": "data/processed/corpus_field.jsonl",
    "fixed": "data/processed/corpus_fixed128.jsonl",
}


def get_dense_retriever(chunking: str, model_key: str) -> DenseRetriever:
    """Loads a previously built FAISS index if present (see build_dense_index.py's
    <chunking>_<model_key> tag convention); otherwise builds and caches one."""
    tag = f"{chunking}_{model_key}"
    index_path = FAISS_DIR / f"{tag}.index"
    meta_path = FAISS_DIR / f"{tag}.meta.pkl"
    if index_path.exists() and meta_path.exists():
        return DenseRetriever.load(str(index_path), str(meta_path))

    retriever = DenseRetriever.from_jsonl(CHUNK_PATHS[chunking], model_key=model_key)
    FAISS_DIR.mkdir(parents=True, exist_ok=True)
    retriever.save(str(index_path), str(meta_path))
    return retriever


def build_base_retriever(config: dict):
    chunks_path = CHUNK_PATHS[config["chunking"]]
    kind = config["retriever"]

    if kind == "bm25":
        return BM25Retriever.from_jsonl(chunks_path, k1=config.get("k1", 1.2), b=config.get("b", 0.6))
    if kind == "dense":
        return get_dense_retriever(config["chunking"], config.get("embedding_model", "minilm"))
    if kind == "hybrid":
        bm25 = BM25Retriever.from_jsonl(chunks_path, k1=config.get("k1", 1.2), b=config.get("b", 0.6))
        dense = get_dense_retriever(config["chunking"], config.get("embedding_model", "minilm"))
        return HybridRetriever([bm25, dense], candidate_k=config.get("candidate_k", 50), c=config.get("rrf_c", 60))
    raise ValueError(f"unknown retriever kind: {kind}")


def build_retriever(config: dict):
    base = build_base_retriever(config)
    if config.get("reranker"):
        return RerankingRetriever(base, candidate_k=config.get("candidate_k", 50), model_name=config["reranker"])
    return base


def load_qa(path: str) -> list[QARecord]:
    with open(path, encoding="utf-8") as f:
        return [QARecord(**json.loads(line)) for line in f]


def main(config_path: str, qa_path: str, out_csv: str) -> None:
    with open(config_path, encoding="utf-8") as f:
        config = json.load(f)

    retriever = build_retriever(config)
    questions = load_qa(qa_path)
    result = evaluate_retriever(retriever, questions)

    print(f"config: {config}")
    print("metrics:")
    for k, v in result["metrics"].items():
        print(f"  {k}: {v}")

    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for k, v in result["metrics"].items():
            writer.writerow([k, v])
    print(f"saved {out_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--qa", default="data/qa/test.jsonl")
    parser.add_argument("--out", help="defaults to data/qa/results/<config name>.csv")
    args = parser.parse_args()
    # Result CSVs are named after their config, so the documented command
    # regenerates the file it is meant to regenerate.
    out_csv = args.out or f"data/qa/results/{Path(args.config).stem}.csv"
    main(args.config, args.qa, out_csv)
