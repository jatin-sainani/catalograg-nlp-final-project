"""Product-level retrieval metrics and the chunk-level dedupe they depend on."""
import pytest

from askaboutproducts.data.schema import QARecord
from askaboutproducts.evaluation.retrieval import evaluate_retriever
from askaboutproducts.retrieval.base import Retriever, SearchResult, dedupe_by_product


def result(chunk_id: str, product_id: str, score: float) -> SearchResult:
    return SearchResult(chunk_id=chunk_id, product_id=product_id, score=score, text="")


class FixedRetriever(Retriever):
    """Returns the same ranking for every query."""

    def __init__(self, results: list[SearchResult]):
        self.results = results
        self.requested_k = None

    def retrieve(self, query: str, k: int) -> list[SearchResult]:
        self.requested_k = k
        return self.results[:k]


def question(qid: str, product_id: str, qtype: str = "attribute_lookup") -> QARecord:
    return QARecord(
        question_id=qid,
        question="q?",
        question_type=qtype,
        relevant_product_ids=[product_id],
        reference_answer="a",
    )


class TestDedupeByProduct:
    def test_keeps_the_best_scoring_chunk_per_product(self):
        deduped = dedupe_by_product([
            result("P1::a", "P1", 0.9),
            result("P1::b", "P1", 0.4),
            result("P2::a", "P2", 0.7),
        ])
        assert [r.chunk_id for r in deduped] == ["P1::a", "P2::a"]

    def test_returns_results_in_descending_score_order(self):
        deduped = dedupe_by_product([
            result("P1::a", "P1", 0.2),
            result("P2::a", "P2", 0.8),
        ])
        assert [r.product_id for r in deduped] == ["P2", "P1"]

    def test_a_product_is_not_penalized_for_having_many_chunks(self):
        # The gold product sits below two chunks of a single distractor. After
        # dedupe it must rank 2 rather than 3. Otherwise a strategy that splits
        # products into more chunks would score worse for that reason alone.
        deduped = dedupe_by_product([
            result("D1::a", "D1", 0.9),
            result("D1::b", "D1", 0.8),
            result("GOLD", "GOLD", 0.7),
        ])
        assert [r.product_id for r in deduped] == ["D1", "GOLD"]


class TestEvaluateRetriever:
    def test_gold_at_rank_three(self):
        retriever = FixedRetriever([
            result("A", "A", 0.9), result("B", "B", 0.8), result("GOLD", "GOLD", 0.7),
        ])
        metrics = evaluate_retriever(retriever, [question("q1", "GOLD")])["metrics"]
        assert metrics["recall@1"] == 0.0
        assert metrics["recall@3"] == 1.0
        assert metrics["mrr"] == pytest.approx(1 / 3)

    def test_gold_at_rank_one(self):
        retriever = FixedRetriever([result("GOLD", "GOLD", 0.9), result("A", "A", 0.8)])
        metrics = evaluate_retriever(retriever, [question("q1", "GOLD")])["metrics"]
        assert metrics["recall@1"] == 1.0
        assert metrics["mrr"] == 1.0

    def test_missing_gold_scores_zero(self):
        retriever = FixedRetriever([result("A", "A", 0.9)])
        metrics = evaluate_retriever(retriever, [question("q1", "GOLD")])["metrics"]
        assert metrics["recall@20"] == 0.0
        assert metrics["mrr"] == 0.0

    def test_unanswerable_questions_are_excluded(self):
        # There is no relevant product to retrieve for an unanswerable question,
        # so retrieval is scored on the answerable subset only.
        retriever = FixedRetriever([result("GOLD", "GOLD", 0.9)])
        questions = [
            question("q1", "GOLD"),
            question("q2", "GOLD"),
            question("q3", "GOLD", qtype="unanswerable"),
        ]
        metrics = evaluate_retriever(retriever, questions)["metrics"]
        assert metrics["n_questions"] == 2

    def test_per_question_ranks_are_reported(self):
        retriever = FixedRetriever([result("A", "A", 0.9), result("GOLD", "GOLD", 0.8)])
        out = evaluate_retriever(retriever, [question("q1", "GOLD")])
        assert out["per_question"] == [{"question_id": "q1", "rank": 2}]
