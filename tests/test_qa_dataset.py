"""The QA set, its verification pass, and the dev/test split.

These read only tracked files and use nothing outside the standard library, so
they run on a fresh checkout with no corpus, no indexes and no models.
"""
import csv
import json
import random
import re
from collections import Counter

import pytest


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


@pytest.fixture
def drafts(repo_root):
    return {q["question_id"]: q for q in load_jsonl(repo_root / "data/qa/draft_questions.jsonl")}


@pytest.fixture
def review_rows(repo_root):
    with open(repo_root / "data/qa/review_sheet.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@pytest.fixture
def verified(repo_root):
    return load_jsonl(repo_root / "data/qa/verified_questions.jsonl")


def _key(word: str) -> str:
    return re.sub(r"[^a-z0-9]", "", word.lower())


def collapse_repeated_runs(text: str) -> str:
    """Removes an immediately-repeated run of words, longest run first.

    The drafting template rendered "the {brand} {title}", but many catalog
    titles already begin with the brand, so the brand came out twice.
    """
    words = text.split(" ")
    changed = True
    while changed:
        changed = False
        keys = [_key(w) for w in words]
        n = len(words)
        for run in range(n // 2, 0, -1):
            for i in range(n - 2 * run + 1):
                if keys[i:i + run] == keys[i + run:i + 2 * run] and all(keys[i:i + run]):
                    del words[i:i + run]
                    changed = True
                    break
            if changed:
                break
    return " ".join(words)


class TestReviewSheet:
    def test_every_row_has_a_verdict(self, review_rows):
        assert len(review_rows) == 147
        assert all(r["verdict"] in ("OK", "EDIT") for r in review_rows)

    def test_verdict_counts(self, review_rows):
        counts = Counter(r["verdict"] for r in review_rows)
        assert counts["EDIT"] == 44
        assert counts["OK"] == 103
        assert counts["REJECT"] == 0

    def test_all_edits_are_attribute_lookup(self, review_rows):
        edited = {r["question_type"] for r in review_rows if r["verdict"] == "EDIT"}
        assert edited == {"attribute_lookup"}

    def test_ok_rows_are_verbatim_drafts(self, review_rows, drafts):
        for row in review_rows:
            if row["verdict"] == "OK":
                assert row["question"] == drafts[row["question_id"]]["question"]

    def test_edits_left_answers_and_targets_untouched(self, review_rows, drafts):
        for row in review_rows:
            draft = drafts[row["question_id"]]
            assert row["reference_answer"] == draft["reference_answer"]
            assert row["relevant_product_ids"] == ";".join(draft["relevant_product_ids"])

    def test_each_edit_is_exactly_a_collapsed_duplicate_run(self, review_rows, drafts):
        # The corrections were a single systematic template artifact, so they
        # are all reproducible by collapsing the duplicated run.
        for row in review_rows:
            draft_question = drafts[row["question_id"]]["question"]
            if row["verdict"] == "EDIT":
                assert collapse_repeated_runs(draft_question) == row["question"]
            else:
                assert collapse_repeated_runs(draft_question) == draft_question

    def test_the_corrected_wording_of_a_known_question(self, review_rows):
        row = next(r for r in review_rows if r["question_id"] == "q_0013")
        assert row["question"] == "What color is the Mewaii 44in Long Cat?"


class TestVerifiedSet:
    def test_composition_by_question_type(self, verified):
        assert len(verified) == 147
        assert Counter(q["question_type"] for q in verified) == {
            "attribute_lookup": 90,
            "description_lookup": 19,
            "comparison": 19,
            "unanswerable": 19,
        }

    def test_every_record_is_marked_verified(self, verified, repo_root):
        for path in ("verified_questions", "dev", "test"):
            records = load_jsonl(repo_root / f"data/qa/{path}.jsonl")
            assert all(q["verified"] is True for q in records)

    def test_no_question_was_rejected(self, verified, drafts):
        assert {q["question_id"] for q in verified} == set(drafts)


class TestSplit:
    def test_split_sizes(self, repo_root):
        assert len(load_jsonl(repo_root / "data/qa/dev.jsonl")) == 30
        assert len(load_jsonl(repo_root / "data/qa/test.jsonl")) == 117

    def test_test_set_has_a_hundred_answerable_questions(self, repo_root):
        test = load_jsonl(repo_root / "data/qa/test.jsonl")
        unanswerable = [q for q in test if q["question_type"] == "unanswerable"]
        assert len(unanswerable) == 17
        assert len(test) - len(unanswerable) == 100

    def test_dev_and_test_partition_the_verified_set(self, repo_root, verified):
        dev = {q["question_id"] for q in load_jsonl(repo_root / "data/qa/dev.jsonl")}
        test = {q["question_id"] for q in load_jsonl(repo_root / "data/qa/test.jsonl")}
        assert dev & test == set()
        assert dev | test == {q["question_id"] for q in verified}

    def test_split_is_reproducible(self, repo_root, verified):
        # The seeded shuffle is what lets the QA pipeline be re-run without
        # invalidating the per-question result CSVs, which key on question_id.
        shuffled = list(verified)
        random.Random(42).shuffle(shuffled)
        dev_ids = [q["question_id"] for q in load_jsonl(repo_root / "data/qa/dev.jsonl")]
        test_ids = [q["question_id"] for q in load_jsonl(repo_root / "data/qa/test.jsonl")]
        assert [q["question_id"] for q in shuffled[:30]] == dev_ids
        assert [q["question_id"] for q in shuffled[30:]] == test_ids
