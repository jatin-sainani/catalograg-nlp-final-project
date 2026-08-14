"""Builds data/processed/products.parquet.

Filters Amazon-M2 to one English locale (UK) and three keyword-derived
categories (electronics, kitchen, toys_games), cleans it, and samples down to a
12k-product experimental corpus. The raw file has no category column, so the
categories are derived by keyword matching on the title.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from askaboutproducts.data.clean import (
    assign_category,
    clean_price,
    drop_exact_duplicates,
    has_minimum_attributes,
    normalize_text_fields,
)
from askaboutproducts.data.load import load_raw_products

LOCALE = "UK"
CATEGORY_SAMPLE_SIZES = {"electronics": 5000, "kitchen": 4000, "toys_games": 3000}
RANDOM_SEED = 42


def build(raw_csv: str, out_path: str) -> pd.DataFrame:
    df = load_raw_products(raw_csv, locale=LOCALE)
    print(f"loaded {len(df)} {LOCALE} rows")

    df = drop_exact_duplicates(df)

    df["category"] = assign_category(df["title"])
    df = df[df["category"] != "none"].copy()
    print(f"after category assignment: {len(df)} rows across {df['category'].value_counts().to_dict()}")

    df["price_raw"] = df["price"]
    df["price"] = clean_price(df["price_raw"])

    df["title_raw"] = df["title"]
    df["desc_raw"] = df["desc"]
    df = normalize_text_fields(df)

    df = df[has_minimum_attributes(df)].copy()
    print(f"after min-attribute filter: {len(df)} rows")

    sampled = []
    for category, n in CATEGORY_SAMPLE_SIZES.items():
        sub = df[df["category"] == category]
        n = min(n, len(sub))
        sampled.append(sub.sample(n=n, random_state=RANDOM_SEED))
    df = pd.concat(sampled, ignore_index=True)
    df = df.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)  # shuffle
    print(f"final corpus: {len(df)} rows")

    df = df.rename(columns={"id": "product_id"})
    columns = [
        "product_id", "locale", "category",
        "title", "title_raw",
        "brand", "price", "price_raw",
        "color", "size", "model", "material", "author",
        "desc", "desc_raw",
    ]
    df = df[columns]

    df.to_parquet(out_path, index=False)
    print(f"saved {out_path}")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-csv", default="kaggle/products_train.csv")
    parser.add_argument("--out", default="data/processed/products.parquet")
    args = parser.parse_args()
    build(args.raw_csv, args.out)
