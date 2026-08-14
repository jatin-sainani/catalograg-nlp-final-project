"""Deterministic answer scoring.

Every reported generation accuracy comes out of score_answer, so these tests
pin the behaviour that is actually implemented. Several cases use the real
prediction/reference strings from data/qa/results/generation_*.csv.
"""
from askaboutproducts.evaluation.generation import (
    exact_match,
    is_abstention,
    numeric_equality,
    parse_answer_value,
    score_answer,
    token_f1,
)
from askaboutproducts.generation.prompts import ABSTENTION_TEXT


class TestParseAnswerValue:
    def test_extracts_value_from_the_requested_two_line_format(self):
        assert parse_answer_value("Answer: Black\nSource: [B01]") == "Black"

    def test_strips_a_trailing_source_line_without_an_answer_label(self):
        assert parse_answer_value("ANGELEMM\nSource: [B09QGNX6HK]") == "ANGELEMM"

    def test_strips_a_leading_field_label(self):
        # The 0.5B model habitually answers "Color: Gray" instead of "Gray".
        assert parse_answer_value("Color: Gray Cat\nSource: [B0B5D1LK6W]") == "Gray Cat"

    def test_passes_a_bare_value_through(self):
        assert parse_answer_value("Black") == "Black"

    def test_leaves_the_abstention_sentence_intact(self):
        assert parse_answer_value(ABSTENTION_TEXT) == ABSTENTION_TEXT


class TestPrimitives:
    def test_exact_match_ignores_case_and_punctuation(self):
        assert exact_match("Gray Cat", "gray cat!") is True

    def test_numeric_equality_within_tolerance(self):
        assert numeric_equality("26.99", "26.99") is True
        assert numeric_equality("26.995", "26.99") is True
        assert numeric_equality("27.99", "26.99") is False

    def test_numeric_equality_returns_none_without_a_number(self):
        assert numeric_equality("Gray", "Black") is None

    def test_token_f1_is_zero_without_overlap(self):
        assert token_f1("red", "blue") == 0.0

    def test_is_abstention_matches_a_prefix_of_a_longer_sentence(self):
        longer = ABSTENTION_TEXT[:-1] + " to determine the answer."
        assert is_abstention(longer) is True
        assert is_abstention("Answer: Black") is False


class TestScoreAnswer:
    def test_price_question_scored_numerically(self):
        score = score_answer("Answer: 26.99\nSource: [B01]", "26.99", "attribute_lookup")
        assert score["correct"] is True
        assert score["metric"] == "numeric_equality"

    def test_price_with_a_currency_symbol_still_matches(self):
        score = score_answer("Answer: £26.99", "26.99", "attribute_lookup")
        assert score["correct"] is True

    def test_yes_no_leniency_accepts_a_qualified_yes(self):
        score = score_answer("Yes, it is waterproof.", "Yes", "description_lookup")
        assert score["correct"] is True
        assert score["metric"] == "yes_no"

    def test_yes_no_requires_the_answer_to_start_with_the_reference(self):
        # q_0859: substantively right, but does not begin with "Yes".
        score = score_answer(
            "The ANYHI C Table End is described as waterproof by the manufacturer.",
            "Yes",
            "description_lookup",
        )
        assert score["correct"] is False

    def test_comparison_correct_by_cited_product_id(self):
        score = score_answer(
            "ANGELEMM Halloween Toys\nSource: [B099FB3Y1Y]",
            "ANGELEMM Halloween Toys for [B099FB3Y1Y]",
            "comparison",
        )
        assert score["correct"] is True
        assert score["metric"] == "id_or_text_match"

    def test_comparison_correct_by_restated_title(self):
        score = score_answer(
            "ANGELEMM Halloween Toys for", "ANGELEMM Halloween Toys for [B099FB3Y1Y]", "comparison"
        )
        assert score["correct"] is True

    def test_comparison_wrong_when_the_cited_id_is_wrong(self):
        # q_1535: right brand, wrong product ID, and "ANGELEMM" alone scores
        # F1 0.4 against the reference title, below the 0.5 threshold.
        score = score_answer(
            "ANGELEMM\nSource: [B09QGNX6HK]",
            "ANGELEMM Halloween Toys for [B099FB3Y1Y]",
            "comparison",
        )
        assert score["correct"] is False

    def test_unanswerable_correct_only_when_abstaining(self):
        score = score_answer(ABSTENTION_TEXT, ABSTENTION_TEXT, "unanswerable")
        assert score["correct"] is True
        assert score["abstained"] is True

    def test_unanswerable_wrong_when_fabricating_an_answer(self):
        # q_1565 under hybrid+reranker.
        score = score_answer(
            "The product works with a European power socket.\nSource: [B09WTK1SHZ]",
            ABSTENTION_TEXT,
            "unanswerable",
        )
        assert score["correct"] is False
        assert score["abstained"] is False

    def test_abstaining_on_an_answerable_question_is_wrong(self):
        score = score_answer(ABSTENTION_TEXT, "Black", "attribute_lookup")
        assert score["correct"] is False
        assert score["metric"] == "unexpected_abstention"

    def test_f1_is_recorded_but_does_not_decide_correctness(self):
        # q_0013: the answer contains the reference but is not in the requested
        # format, so it scores incorrect despite a non-zero F1.
        score = score_answer(
            "The Mewaii Mewaii 44in Long Cat has a gray color.", "Gray Cat", "attribute_lookup"
        )
        assert score["correct"] is False
        assert score["f1"] > 0
        assert score["metric"] == "exact_match+f1"

    def test_label_stripping_recovers_an_otherwise_correct_answer(self):
        # Same question under oracle context: the label prefix is stripped and
        # the bare value matches exactly.
        score = score_answer("Color: Gray Cat\nSource: [B0B5D1LK6W]", "Gray Cat", "attribute_lookup")
        assert score["correct"] is True
        assert score["f1"] == 1.0
