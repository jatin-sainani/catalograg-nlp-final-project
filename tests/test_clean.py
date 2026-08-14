"""Cleaning logic. The price sentinel and the cross-ID duplicates are the two
data-quality findings the corpus statistics depend on.
"""
import numpy as np
import pandas as pd

from askaboutproducts.data.clean import (
    PRICE_MISSING_SENTINEL,
    assign_category,
    clean_price,
    drop_exact_duplicates,
    has_minimum_attributes,
    normalize_whitespace,
)


def test_clean_price_nulls_the_missing_sentinel():
    prices = pd.Series([9.99, PRICE_MISSING_SENTINEL, 120.0])
    cleaned = clean_price(prices)
    assert cleaned.iloc[0] == 9.99
    assert pd.isna(cleaned.iloc[1])
    assert cleaned.iloc[2] == 120.0


def test_clean_price_nulls_zero_and_negative():
    cleaned = clean_price(pd.Series([0.0, -5.0, 0.01]))
    assert pd.isna(cleaned.iloc[0])
    assert pd.isna(cleaned.iloc[1])
    assert cleaned.iloc[2] == 0.01


def test_assign_category_uses_priority_order():
    # "usb" (electronics) and "kitchen" both match; electronics is checked first.
    titles = pd.Series(["USB kitchen scale display"])
    assert assign_category(titles).iloc[0] == "electronics"


def test_assign_category_returns_none_for_unmatched_title():
    assert assign_category(pd.Series(["Garden hose reel"])).iloc[0] == "none"


def test_assign_category_respects_word_boundaries():
    # "cupboard" contains "cup" but must not be pulled into kitchen.
    assert assign_category(pd.Series(["Cupboard organiser rail"])).iloc[0] == "none"
    assert assign_category(pd.Series(["Set of 4 cups"])).iloc[0] == "kitchen"


def test_normalize_whitespace_collapses_runs_and_empties_to_none():
    assert normalize_whitespace("  a   b \n c ") == "a b c"
    assert normalize_whitespace("   ") is None
    assert normalize_whitespace(np.nan) is None


def test_drop_exact_duplicates_removes_rows_identical_but_for_id():
    df = pd.DataFrame([
        {"id": "A1", "title": "Kettle", "brand": "Brava"},
        {"id": "A2", "title": "Kettle", "brand": "Brava"},
        {"id": "A3", "title": "Toaster", "brand": "Brava"},
    ])
    out = drop_exact_duplicates(df)
    assert len(out) == 2
    assert set(out["title"]) == {"Kettle", "Toaster"}


def test_drop_exact_duplicates_removes_repeated_ids():
    df = pd.DataFrame([
        {"id": "A1", "title": "Kettle", "brand": "Brava"},
        {"id": "A1", "title": "Kettle v2", "brand": "Brava"},
    ])
    assert len(drop_exact_duplicates(df)) == 1


def test_has_minimum_attributes_rejects_title_only_rows():
    df = pd.DataFrame([
        {"title": "Lonely product", "desc": None, "color": None, "material": None, "brand": None},
        {"title": "Grounded product", "desc": None, "color": None, "material": None, "brand": "Acme"},
        {"title": None, "desc": "orphan description", "color": None, "material": None, "brand": "Acme"},
    ])
    keep = has_minimum_attributes(df)
    assert list(keep) == [False, True, False]
