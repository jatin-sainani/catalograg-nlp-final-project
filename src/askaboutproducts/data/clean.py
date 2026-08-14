import re

import numpy as np
import pandas as pd

# The KDD Cup 2023 / Amazon-M2 products file encodes missing price as this exact
# sentinel value rather than leaving the cell blank. Confirmed by inspection:
# ~19% of categorized UK rows carry this literal value across wildly different
# product types (yogurt, bike mudguards, video games), which only makes sense
# if it is a missing-value placeholder rather than a real price.
PRICE_MISSING_SENTINEL = 40000000.07

TEXT_FIELDS = ["title", "brand", "color", "size", "model", "material", "author", "desc"]

CATEGORY_PATTERNS = {
    "electronics": r"\b(?:bluetooth|wireless|headphone|earbud|earphone|charger|charging|usb-c|usb|cable|mouse|keyboard|speaker|webcam|laptop|tablet|smartwatch|power ?bank|hdmi|adapter|phone case|iphone|samsung galaxy)\b",
    "kitchen": r"\b(?:kitchen|mug|saucepan|frying pan|cutlery|kettle|cookware|baking|muffin|cups?\b|bowl|plate|utensil|blender|toaster|chopping board|tupperware|food storage)\b",
    "toys_games": r"\b(?:toy|kids|children|lego|playmobil|puzzle|jigsaw|diamond painting|board game|action figure|plush|doll)\b",
}
# Priority order: a title matching an earlier category is not re-checked against later ones.
CATEGORY_ORDER = ["electronics", "kitchen", "toys_games"]


def normalize_whitespace(value):
    if pd.isna(value):
        return None
    value = re.sub(r"\s+", " ", str(value)).strip()
    return value or None


def normalize_text_fields(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in TEXT_FIELDS:
        df[col] = df[col].map(normalize_whitespace)
    return df


def assign_category(title: pd.Series) -> pd.Series:
    title_lower = title.str.lower()
    assigned = pd.Series("none", index=title.index)
    for name in CATEGORY_ORDER:
        pattern = CATEGORY_PATTERNS[name]
        mask = (assigned == "none") & title_lower.str.contains(pattern, regex=True, na=False)
        assigned[mask] = name
    return assigned


def clean_price(price_raw: pd.Series) -> pd.Series:
    """Null out the missing-value sentinel and non-positive prices; genuine
    catalog prices in this corpus are always > 0."""
    price = price_raw.replace(PRICE_MISSING_SENTINEL, np.nan)
    price = price.mask(price <= 0, np.nan)
    return price


def drop_exact_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.drop_duplicates(subset="id", keep="first")
    df = df.drop_duplicates(subset=[c for c in df.columns if c != "id"], keep="first")
    removed = before - len(df)
    if removed:
        print(f"drop_exact_duplicates: removed {removed} rows")
    return df


def has_minimum_attributes(df: pd.DataFrame) -> pd.Series:
    """Keeps rows with a title plus at least one other populated attribute; a
    title-only row gives a factual question nothing to be grounded in."""
    has_title = df["title"].notna()
    has_secondary = df[["desc", "color", "material", "brand"]].notna().any(axis=1)
    return has_title & has_secondary
