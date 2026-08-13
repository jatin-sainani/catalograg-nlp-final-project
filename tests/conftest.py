"""Shared fixtures.

Everything here is synthetic or read from tracked files. No test may need the
raw Amazon-M2 CSV, the FAISS indexes, or a model download.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

PRODUCT_COLUMNS = [
    "product_id", "locale", "category", "title", "title_raw", "brand",
    "price", "price_raw", "color", "size", "model", "material", "author",
    "desc", "desc_raw",
]


@pytest.fixture
def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


@pytest.fixture
def products_df() -> pd.DataFrame:
    """Four products with the columns build_corpus.py emits.

    P2 has no color/material/desc and P3 has no brand, so the null-skipping
    paths in every chunker are exercised.
    """
    rows = [
        {
            "product_id": "P1", "locale": "uk", "category": "electronics",
            "title": "Acme Wireless Headphones", "title_raw": "Acme Wireless Headphones",
            "brand": "Acme", "price": 39.99, "price_raw": 39.99,
            "color": "Black", "size": "One Size", "model": "AC-100",
            "material": "Plastic", "author": None,
            "desc": "Over-ear headphones with 20 hour battery.",
            "desc_raw": "Over-ear headphones with 20 hour battery.",
        },
        {
            "product_id": "P2", "locale": "uk", "category": "kitchen",
            "title": "Brava Stainless Kettle", "title_raw": "Brava Stainless Kettle",
            "brand": "Brava", "price": 24.50, "price_raw": 24.50,
            "color": np.nan, "size": "1.7L", "model": np.nan,
            "material": np.nan, "author": None,
            "desc": np.nan, "desc_raw": np.nan,
        },
        {
            "product_id": "P3", "locale": "uk", "category": "toys_games",
            "title": "Jigsaw Puzzle 1000 Piece", "title_raw": "Jigsaw Puzzle 1000 Piece",
            "brand": np.nan, "price": 12.00, "price_raw": 12.00,
            "color": "Multicolour", "size": np.nan, "model": np.nan,
            "material": "Cardboard", "author": None,
            "desc": "A thousand piece landscape puzzle.",
            "desc_raw": "A thousand piece landscape puzzle.",
        },
        {
            "product_id": "P4", "locale": "uk", "category": "electronics",
            "title": "Delta USB Cable", "title_raw": "Delta USB Cable",
            "brand": "Delta", "price": 7.99, "price_raw": 7.99,
            "color": "White", "size": "2m", "model": "D-2",
            "material": "Nylon", "author": None,
            "desc": "Braided charging cable.", "desc_raw": "Braided charging cable.",
        },
    ]
    return pd.DataFrame(rows, columns=PRODUCT_COLUMNS)


class FakeTokenizer:
    """Whitespace tokenizer standing in for the MiniLM tokenizer.

    build_fixed_length_chunks takes a tokenizer argument precisely so the
    chunking logic can be tested without pulling a model off the network.
    """

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        self._vocab = text.split()
        return list(range(len(self._vocab)))

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(self._vocab[i] for i in ids)


@pytest.fixture
def fake_tokenizer() -> FakeTokenizer:
    return FakeTokenizer()
