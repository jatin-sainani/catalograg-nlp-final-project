"""Prompt construction."""
from askaboutproducts.generation.prompts import (
    ABSTENTION_TEXT,
    SYSTEM_PROMPT,
    build_messages,
    format_context_block,
)

CONTEXTS = [
    {"product_id": "P1", "text": "Title: Kettle\nColor: Black"},
    {"product_id": "P2", "text": "Title: Toaster"},
]


def test_context_block_labels_each_product_with_its_id():
    block = format_context_block(CONTEXTS)
    assert block == "[P1]\nTitle: Kettle\nColor: Black\n\n[P2]\nTitle: Toaster"


def test_context_block_is_empty_without_contexts():
    assert format_context_block([]) == ""


def test_build_messages_returns_a_system_and_user_turn():
    messages = build_messages("What color is it?", CONTEXTS)
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[0]["content"] == SYSTEM_PROMPT


def test_user_turn_carries_both_the_context_and_the_question():
    user = build_messages("What color is it?", CONTEXTS)[1]["content"]
    assert "What color is it?" in user
    assert "[P1]" in user
    assert "Title: Toaster" in user


def test_system_prompt_uses_the_shared_abstention_sentence():
    # Scoring detects abstention by matching ABSTENTION_TEXT, so rewording the
    # prompt's abstention sentence without updating the constant would silently
    # break every unanswerable score.
    assert ABSTENTION_TEXT in SYSTEM_PROMPT
