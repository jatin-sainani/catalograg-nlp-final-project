"""Standalone entry point for CatalogRAG.

Runs three things in order, skipping any stage whose inputs are missing and
saying why:

  1. the evaluation results behind the reported tables (needs data/qa/ only),
  2. live BM25 retrieval over the 12k-product catalog (needs data/processed/),
  3. local answer generation with Qwen2.5-0.5B (needs the model in the cache).

    python demo.py                      everything the machine can support
    python demo.py --mode results       stored results only
    python demo.py --mode retrieval     stored results + live retrieval
    python demo.py --mode full          also generate answers (~1GB download)
    python demo.py --question "..."     run one ad-hoc query

This is the non-interactive run, and it needs no downloads. For typing
questions and comparing retrieval configurations side by side in a browser,
use the Streamlit app instead: streamlit run app/streamlit_app.py
"""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

CORPUS = ROOT / "data/processed/corpus_whole.jsonl"
RESULTS = ROOT / "data/qa/results"
TEST_QA = ROOT / "data/qa/test.jsonl"

# The tuned BM25 parameters used for the reported single-retriever results.
BM25_K1, BM25_B = 0.8, 0.9

RETRIEVAL_RUNS = [
    ("Whole-product chunking", "stage1_chunking_whole"),
    ("Fixed-128-token chunking", "stage1_chunking_fixed"),
    ("Field-based chunking", "stage1_chunking_field"),
    ("BM25 (tuned)", "stage2_bm25"),
    ("Dense (BGE-small)", "stage2_dense_b"),
    ("Hybrid RRF (BM25+BGE-small)", "stage2_hybrid_bge"),
    ("Hybrid + cross-encoder reranker", "stage3_hybrid_reranker"),
]

GENERATION_RUNS = [
    ("BM25", "generation_bm25"),
    ("Hybrid (BGE-small)", "generation_hybrid_bge"),
    ("Hybrid + reranker", "generation_hybrid_reranker"),
    ("Oracle context (ceiling)", "generation_oracle"),
]

QUESTION_TYPES = ["attribute_lookup", "description_lookup", "comparison", "unanswerable"]


def rule(title):
    print(f"\n{title}\n{'-' * len(title)}")


def load_test_questions():
    with open(TEST_QA, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def show_stored_results():
    """Prints the evaluation results the reported tables were built from."""
    rule("Retrieval (100 answerable test questions)")
    print(f"{'configuration':<34}{'R@1':>7}{'R@5':>7}{'MRR':>8}")
    for label, name in RETRIEVAL_RUNS:
        path = RESULTS / f"{name}.csv"
        if not path.exists():
            continue
        with open(path, encoding="utf-8") as f:
            m = {r["metric"]: float(r["value"]) for r in csv.DictReader(f)}
        print(f"{label:<34}{m['recall@1']:>7.2f}{m['recall@5']:>7.2f}{m['mrr']:>8.3f}")

    rule("Generation accuracy (117 test questions)")
    header = f"{'configuration':<30}{'overall':>9}"
    header += "".join(f"{t.split('_')[0][:8]:>10}" for t in QUESTION_TYPES)
    print(header)
    for label, name in GENERATION_RUNS:
        path = RESULTS / f"{name}.csv"
        if not path.exists():
            continue
        with open(path, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        correct = [r for r in rows if r["correct"].strip().lower() in ("true", "1")]
        line = f"{label:<30}{len(correct) / len(rows):>9.3f}"
        for qtype in QUESTION_TYPES:
            subset = [r for r in rows if r["question_type"] == qtype]
            hits = sum(1 for r in subset if r["correct"].strip().lower() in ("true", "1"))
            line += f"{hits / len(subset):>10.2f}" if subset else f"{'-':>10}"
        print(line)
    print("\nReranking gives the best retrieval and the worst generation accuracy.")
    print("The oracle row is the generator's ceiling with retrieval removed entirely.")


def build_retriever():
    """Builds BM25 over the whole-product corpus. Takes about a second."""
    from catalograg.retrieval.bm25 import BM25Retriever

    print(f"building BM25 over {CORPUS.name} (k1={BM25_K1}, b={BM25_B}) ...")
    return BM25Retriever.from_jsonl(str(CORPUS), k1=BM25_K1, b=BM25_B)


def sample_questions(questions, per_type=1):
    """One question per type, taken in file order so the demo is repeatable."""
    picked = []
    for qtype in QUESTION_TYPES:
        matching = [q for q in questions if q["question_type"] == qtype]
        picked.extend(matching[:per_type])
    return picked


def show_live_retrieval(retriever, questions):
    from catalograg.retrieval.base import dedupe_by_product

    rule("Live retrieval")
    for q in sample_questions(questions):
        results = dedupe_by_product(retriever.retrieve(q["question"], 20))
        gold = set(q["relevant_product_ids"])
        ranked = [r.product_id for r in results]
        # Comparison questions name two products, so report whichever the
        # retriever surfaced first.
        hit = next(((i, pid) for i, pid in enumerate(ranked, 1) if pid in gold), None)

        print(f"\n[{q['question_id']}] {q['question_type']}")
        print(f"  Q: {q['question']}")
        print(f"  reference: {q['reference_answer']}")
        if q["question_type"] == "unanswerable":
            print("  no target product (this question is unanswerable by design)")
        elif hit:
            print(f"  gold product {hit[1]} found at rank {hit[0]}")
        else:
            print(f"  no gold product ({', '.join(sorted(gold))}) in the top 20")
        for r in results[:3]:
            snippet = " ".join(r.text.split())[:80]
            print(f"    {r.product_id}  score={r.score:6.2f}  {snippet}")


def generator_is_cached():
    """True if the Qwen weights are already downloaded, so a bare run of this
    script never starts a ~1GB download unasked."""
    try:
        from huggingface_hub import try_to_load_from_cache

        from catalograg.generation.answer import DEFAULT_GENERATOR_MODEL

        return isinstance(
            try_to_load_from_cache(DEFAULT_GENERATOR_MODEL, "config.json"), str
        )
    except Exception:
        return False


def show_live_generation(retriever, questions, limit=3):
    # Imported here: loading torch costs a few seconds and the other modes
    # have no use for it.
    from catalograg.evaluation.generation import score_answer
    from catalograg.generation.answer import Generator, contexts_from_results

    rule("Live generation (Qwen2.5-0.5B-Instruct, CPU, greedy)")
    print("loading generator ...")
    generator = Generator()

    for q in sample_questions(questions)[:limit]:
        contexts = contexts_from_results(retriever.retrieve(q["question"], 5))
        prediction = generator.generate(q["question"], contexts, max_new_tokens=60)
        score = score_answer(prediction, q["reference_answer"], q["question_type"])
        print(f"\n[{q['question_id']}] {q['question_type']}")
        print(f"  Q: {q['question']}")
        print(f"  predicted: {prediction!r}")
        print(f"  reference: {q['reference_answer']!r}")
        print(f"  correct={score.get('correct')} via {score.get('metric', 'abstention')}")


def answer_one_question(retriever, question, use_generator):
    from catalograg.retrieval.base import dedupe_by_product

    rule(f"Query: {question}")
    results = dedupe_by_product(retriever.retrieve(question, 5))
    for r in results:
        snippet = " ".join(r.text.split())[:100]
        print(f"  {r.product_id}  score={r.score:6.2f}  {snippet}")

    if not use_generator:
        print("\n(retrieved evidence only; add --mode full to generate an answer)")
        return

    from catalograg.generation.answer import Generator, contexts_from_results

    print("\nloading generator ...")
    generator = Generator()
    contexts = contexts_from_results(results)
    print(f"\nAnswer: {generator.generate(question, contexts, max_new_tokens=60)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run CatalogRAG end to end.")
    parser.add_argument(
        "--mode", choices=["auto", "results", "retrieval", "full"], default="auto"
    )
    parser.add_argument("--question", help="run one ad-hoc query instead of the samples")
    args = parser.parse_args()

    print("CatalogRAG - retrieval-augmented QA over a 12,000-product Amazon-M2 subset")

    skipped = []
    show_stored_results()

    wants_retrieval = args.mode in ("auto", "retrieval", "full") or args.question
    if not wants_retrieval:
        print("\nDone. Use --mode retrieval to run the system live.")
        return 0

    if not CORPUS.exists():
        print(f"\n{CORPUS.relative_to(ROOT)} not found, so the live stages are skipped.")
        print("Build it with: python scripts/build_corpus.py && python scripts/build_chunks.py")
        print("(needs kaggle/products_train.csv, see the report's Appendix A)")
        return 0

    retriever = build_retriever()
    questions = load_test_questions()

    use_generator = args.mode == "full" or (args.mode == "auto" and generator_is_cached())
    if args.mode == "auto" and not use_generator:
        skipped.append(
            "answer generation - run 'python demo.py --mode full' to download "
            "Qwen2.5-0.5B (~1GB) and generate answers"
        )

    if args.question:
        answer_one_question(retriever, args.question, use_generator)
    else:
        show_live_retrieval(retriever, questions)
        if use_generator:
            show_live_generation(retriever, questions)

    if skipped:
        rule("Skipped")
        for item in skipped:
            print(f"  {item}")
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
