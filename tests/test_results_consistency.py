"""Guards the reported numbers against accidental damage.

The tables in the report are built from data/qa/results/. These tests
recompute them from those files so a stray re-run or an edited CSV shows up as
a failure rather than a silent disagreement with the write-up.
"""
import csv
import json
from collections import Counter

import pytest

RESULTS = "data/qa/results"

# Recall@1, Recall@5, MRR per retrieval configuration.
RETRIEVAL_TABLES = {
    "stage1_chunking_whole": (0.77, 0.90, 0.825),
    "stage1_chunking_fixed": (0.75, 0.93, 0.823),
    "stage1_chunking_field": (0.62, 0.81, 0.708),
    "stage2_bm25": (0.87, 0.97, 0.907),
    "stage2_dense_a": (0.77, 0.90, 0.825),
    "stage2_dense_b": (0.83, 0.97, 0.887),
    "stage2_hybrid": (0.84, 0.96, 0.893),
    "stage2_hybrid_bge": (0.86, 0.98, 0.910),
    "stage3_dense_reranker": (0.91, 0.98, 0.941),
    "stage3_hybrid_reranker": (0.91, 0.98, 0.941),
}

# Overall, attribute, description, comparison, unanswerable.
GENERATION_TABLE = {
    "generation_bm25": (0.419, 0.52, 0.00, 0.28, 0.47),
    "generation_hybrid_bge": (0.453, 0.55, 0.08, 0.39, 0.41),
    "generation_hybrid_reranker": (0.350, 0.52, 0.00, 0.11, 0.18),
    "generation_oracle": (0.735, 0.84, 0.85, 0.33, 0.65),
}

QUESTION_TYPES = ["attribute_lookup", "description_lookup", "comparison", "unanswerable"]


def read_metrics(repo_root, name) -> dict:
    with open(repo_root / RESULTS / f"{name}.csv", encoding="utf-8") as f:
        return {r["metric"]: float(r["value"]) for r in csv.DictReader(f)}


def read_generation(repo_root, name) -> list[dict]:
    with open(repo_root / RESULTS / f"{name}.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def is_correct(row) -> bool:
    return row["correct"].strip().lower() in ("true", "1")


@pytest.mark.parametrize("name,expected", RETRIEVAL_TABLES.items())
def test_retrieval_metrics_match_the_report(repo_root, name, expected):
    metrics = read_metrics(repo_root, name)
    recall_1, recall_5, mrr = expected
    assert metrics["recall@1"] == pytest.approx(recall_1, abs=0.0005)
    assert metrics["recall@5"] == pytest.approx(recall_5, abs=0.0005)
    assert metrics["mrr"] == pytest.approx(mrr, abs=0.0005)


@pytest.mark.parametrize("name", RETRIEVAL_TABLES)
def test_retrieval_scored_on_the_hundred_answerable_questions(repo_root, name):
    assert read_metrics(repo_root, name)["n_questions"] == 100


@pytest.mark.parametrize("name,expected", GENERATION_TABLE.items())
def test_generation_accuracy_matches_the_report(repo_root, name, expected):
    rows = read_generation(repo_root, name)
    overall, *by_type = expected
    assert sum(is_correct(r) for r in rows) / len(rows) == pytest.approx(overall, abs=0.0005)
    for qtype, want in zip(QUESTION_TYPES, by_type):
        subset = [r for r in rows if r["question_type"] == qtype]
        assert sum(is_correct(r) for r in subset) / len(subset) == pytest.approx(want, abs=0.005)


@pytest.mark.parametrize("name", GENERATION_TABLE)
def test_generation_covers_the_whole_test_set(repo_root, name):
    with open(repo_root / "data/qa/test.jsonl", encoding="utf-8") as f:
        test_ids = {json.loads(line)["question_id"] for line in f}
    rows = read_generation(repo_root, name)
    assert len(rows) == 117
    assert {r["question_id"] for r in rows} == test_ids


def test_the_two_reranked_configurations_are_identical(repo_root):
    # A cross-encoder scores each pair independently, so once the correct
    # product is in both candidate pools the upstream retriever stops mattering.
    assert read_metrics(repo_root, "stage3_dense_reranker") == read_metrics(
        repo_root, "stage3_hybrid_reranker"
    )


def test_reranking_regressions_against_the_hybrid_baseline(repo_root):
    before = {r["question_id"]: is_correct(r) for r in read_generation(repo_root, "generation_hybrid_bge")}
    after = {r["question_id"]: is_correct(r) for r in read_generation(repo_root, "generation_hybrid_reranker")}
    regressions = [q for q in before if before[q] and not after[q]]
    improvements = [q for q in before if not before[q] and after[q]]
    assert len(regressions) == 17
    assert len(improvements) == 5


def test_regression_breakdown_by_question_type(repo_root):
    before = {r["question_id"]: is_correct(r) for r in read_generation(repo_root, "generation_hybrid_bge")}
    rows = read_generation(repo_root, "generation_hybrid_reranker")
    types = {r["question_id"]: r["question_type"] for r in rows}
    after = {r["question_id"]: is_correct(r) for r in rows}
    counts = Counter(types[q] for q in before if before[q] and not after[q])
    assert counts["comparison"] == 6
    assert counts["attribute_lookup"] == 6
    assert counts["unanswerable"] == 4


def test_every_experiment_config_has_a_result_file(repo_root):
    configs = {p.stem for p in (repo_root / "configs/experiments").glob("*.json")}
    results = {p.stem for p in (repo_root / RESULTS).glob("stage*.csv")}
    assert configs == results
