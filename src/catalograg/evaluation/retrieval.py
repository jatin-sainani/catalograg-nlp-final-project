from catalograg.data.schema import QARecord
from catalograg.retrieval.base import Retriever, dedupe_by_product

RECALL_KS = [1, 3, 5, 10, 20]


def _rank_of_first_relevant(ranked_product_ids: list[str], relevant: set[str]) -> int | None:
    for rank, pid in enumerate(ranked_product_ids, start=1):
        if pid in relevant:
            return rank
    return None


def evaluate_retriever(
    retriever: Retriever, questions: list[QARecord], ks: list[int] = RECALL_KS, max_k: int = 20
) -> dict:
    """Product-level Recall@k and MRR. Chunk-level ranking is deduped to the
    best chunk per product first (Section 11): a system that retrieves the
    right product via three different chunks should not be double-counted or
    penalized relative to one that finds it via a single whole-product doc."""
    answerable = [q for q in questions if q.question_type != "unanswerable"]

    recall_hits = {k: 0 for k in ks}
    reciprocal_ranks = []
    per_question = []

    for q in answerable:
        relevant = set(q.relevant_product_ids)
        results = dedupe_by_product(retriever.retrieve(q.question, max_k))
        ranked_product_ids = [r.product_id for r in results]

        rank = _rank_of_first_relevant(ranked_product_ids, relevant)
        reciprocal_ranks.append(1.0 / rank if rank else 0.0)

        for k in ks:
            hit = rank is not None and rank <= k
            recall_hits[k] += int(hit)

        per_question.append({"question_id": q.question_id, "rank": rank})

    n = len(answerable)
    metrics = {f"recall@{k}": recall_hits[k] / n for k in ks} if n else {}
    metrics["mrr"] = sum(reciprocal_ranks) / n if n else 0.0
    metrics["n_questions"] = n
    return {"metrics": metrics, "per_question": per_question}
