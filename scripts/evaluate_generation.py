"""Phase 7 deliverable: runs the generator over a retrieval config's outputs
(or an oracle context) and reports deterministic answer-quality metrics.

Running the same generator/prompt over both retrieved and oracle contexts
(Section 13) is what lets us tell whether a wrong answer is a retrieval
failure or a generation failure.

Usage:
    python scripts/evaluate_generation.py --config configs/experiments/stage3_hybrid_reranker.json
    python scripts/evaluate_generation.py --oracle
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from catalograg.data.schema import QARecord
from catalograg.evaluation.generation import score_answer
from catalograg.evaluation.reporting import log_run
from catalograg.generation.answer import Generator, contexts_from_results
from catalograg.retrieval.base import SearchResult
from evaluate_retrieval import build_retriever, load_qa  # noqa: E402 (sys.path set above)


def oracle_contexts(question: QARecord, products: pd.DataFrame) -> list[dict]:
    from catalograg.chunking.whole_product import render_whole_product_text

    contexts = []
    for pid in question.relevant_product_ids:
        row = products.loc[products["product_id"] == pid]
        if row.empty:
            continue
        contexts.append({"product_id": pid, "text": render_whole_product_text(row.iloc[0])})
    return contexts


def run(config: dict | None, qa_path: str, products_path: str, out_csv: str, k: int = 5) -> None:
    questions = load_qa(qa_path)
    products = pd.read_parquet(products_path) if config is None else None
    retriever = build_retriever(config) if config is not None else None
    generator = Generator()

    rows = []
    for q in questions:
        if retriever is not None:
            results: list[SearchResult] = retriever.retrieve(q.question, k)
            contexts = contexts_from_results(results)
        else:
            contexts = oracle_contexts(q, products)

        if not contexts:
            prediction = "The provided catalog data does not contain enough information."
        else:
            prediction = generator.generate(q.question, contexts, max_new_tokens=60)

        score = score_answer(prediction, q.reference_answer, q.question_type)
        rows.append({
            "question_id": q.question_id,
            "question_type": q.question_type,
            "prediction": prediction,
            "reference": q.reference_answer,
            **score,
        })
        print(f"[{q.question_id}] {q.question_type:18s} correct={score.get('correct')}  pred={prediction[:60]!r}")

    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)

    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(rows)

    accuracy = sum(r["correct"] for r in rows) / len(rows)
    print(f"\naccuracy: {accuracy:.3f}  (n={len(rows)})  -> {out_csv}")

    run_name = "oracle" if config is None else config.get("run_name", "generation_run")
    log_run(
        {"run_name": run_name, "generator": generator.model_name, "final_k": k, "qa_dataset_version": qa_path},
        {"accuracy": accuracy, "n_questions": len(rows)},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config")
    parser.add_argument("--oracle", action="store_true")
    parser.add_argument("--qa", default="data/qa/test.jsonl")
    parser.add_argument("--products", default="data/processed/products.parquet")
    parser.add_argument("--out", default="data/qa/results/generation_latest.csv")
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    if not args.oracle and not args.config:
        parser.error("pass --config <path> or --oracle")

    cfg = None
    if args.config:
        with open(args.config, encoding="utf-8") as f:
            cfg = json.load(f)

    run(cfg, args.qa, args.products, args.out, k=args.k)
