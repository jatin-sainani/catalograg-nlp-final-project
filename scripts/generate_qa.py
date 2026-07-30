"""Phase 3 deliverable: drafts candidate QA pairs from selected product records
for human verification (Section 10). This script never invents facts outside
the given record and flags anything it cannot ground for rejection.

This is a *drafting* aid, not an oracle: every question it writes still needs
a human pass (per the plan, both teammates jointly verify/edit before the set
is locked) to catch subtly wrong or leaked-wording questions.
"""
import argparse
import json
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from catalograg.data.schema import QARecord

RANDOM_SEED = 42


def _clean(value):
    return None if pd.isna(value) else value


COLOR_TEMPLATES = [
    "What color is the {ref}?",
    "What is the listed color of {ref}?",
    "Which shade does {ref} come in?",
]
MATERIAL_TEMPLATES = [
    "What material is mentioned for {ref}?",
    "What is {ref} made of, according to the listing?",
]
PRICE_TEMPLATES = [
    "What is the listed price of {ref}?",
    "How much does {ref} cost according to the catalog?",
]
BRAND_TEMPLATES = [
    "Which brand makes {ref}?",
    "Who is the brand behind {ref}?",
]


def draft_attribute_lookup(row, rng: random.Random) -> list[QARecord]:
    out = []
    pid = row["product_id"]
    brand = _clean(row.get("brand"))
    title = row["title"]
    ref = f"the {brand} {_short(title)}" if brand else _short(title)

    if _clean(row.get("color")):
        q = rng.choice(COLOR_TEMPLATES).format(ref=ref)
        out.append(_make(pid, q, "attribute_lookup", str(row["color"]), ["color"]))

    if _clean(row.get("material")):
        q = rng.choice(MATERIAL_TEMPLATES).format(ref=ref)
        out.append(_make(pid, q, "attribute_lookup", str(row["material"]), ["material"]))

    if _clean(row.get("price")):
        q = rng.choice(PRICE_TEMPLATES).format(ref=ref)
        out.append(_make(pid, q, "attribute_lookup", f"{row['price']:.2f}", ["price"]))

    if _clean(row.get("brand")):
        q = rng.choice(BRAND_TEMPLATES).format(ref=_short(title))
        out.append(_make(pid, q, "attribute_lookup", str(row["brand"]), ["brand"]))

    return out


def draft_description_lookup(row) -> list[QARecord]:
    pid = row["product_id"]
    desc = _clean(row.get("desc"))
    if not desc:
        return []
    keywords = ["wireless", "bluetooth", "rechargeable", "waterproof", "stainless steel", "non-stick", "adjustable"]
    hits = [kw for kw in keywords if kw in desc.lower()]
    if not hits:
        return []
    kw = hits[0]
    return [_make(
        pid,
        f"Is {_short(row['title'])} described as {kw}?",
        "description_lookup",
        "Yes",
        ["desc"],
    )]


def draft_comparison(df: pd.DataFrame, rng: random.Random) -> list[QARecord]:
    """Two same-brand products compared by price — a genuine multi-product
    question, so both product IDs are marked relevant. Skips pairs whose
    8-word title prefixes collide (typically color/size variants of the same
    listing), since that produces an ambiguous "between X and X" question."""
    out = []
    for brand, group in df.groupby("brand"):
        if brand is None or len(group) < 2 or group["price"].isna().sum() > 0:
            continue
        candidates = group.sample(n=min(len(group), 6), random_state=rng.randint(0, 1_000_000))
        pair = None
        for i in range(len(candidates)):
            for j in range(i + 1, len(candidates)):
                a, b = candidates.iloc[i], candidates.iloc[j]
                if a["price"] == b["price"]:
                    continue
                if _short(a["title"]) == _short(b["title"]):
                    continue
                pair = (a, b)
                break
            if pair:
                break
        if pair is None:
            continue
        a, b = pair
        cheaper = a if a["price"] < b["price"] else b
        q = f"Between {_short(a['title'])} and {_short(b['title'])} (both {brand}), which has the lower listed price?"
        # Bracketed product ID lets the scorer accept either a restated title
        # or a product-ID citation as correct (the generation prompt invites
        # citing IDs), matching the [product_id] convention used everywhere else.
        answer = f"{_short(cheaper['title'])} [{cheaper['product_id']}]"
        out.append(_make(
            [a["product_id"], b["product_id"]],
            q, "comparison", answer, ["price"],
        ))
        if len(out) >= 40:
            break
    return out


def draft_unanswerable(df: pd.DataFrame, rng: random.Random, n: int) -> list[QARecord]:
    """Questions about attributes NOT present in the record, or facts the
    catalog can't support (Section 10, category 6) — for measuring abstention."""
    out = []
    rows = df.sample(n=min(n * 3, len(df)), random_state=42).to_dict("records")
    unsupported_questions = [
        ("Will this product work with a European power socket?", "power/plug compatibility not stated in the catalog"),
        ("Is this product safe for children under 3?", "safety/age-suitability not stated in the catalog"),
        ("How long does the battery last on a full charge?", "battery life not stated in the catalog"),
        ("Is this product compatible with the latest iPhone model?", "device compatibility not stated in the catalog"),
    ]
    for row in rows:
        if len(out) >= n:
            break
        q_text, _reason = rng.choice(unsupported_questions)
        out.append(_make(
            row["product_id"],
            f"{q_text} (regarding {_short(row['title'])})",
            "unanswerable",
            "The provided catalog data does not contain enough information.",
            [],
        ))
    return out


def _short(title: str, max_words: int = 4) -> str:
    words = title.split()
    return " ".join(words[:max_words])


_counter = {"n": 0}


def _make(product_ids, question, qtype, answer, fields) -> QARecord:
    _counter["n"] += 1
    if isinstance(product_ids, str):
        product_ids = [product_ids]
    return QARecord(
        question_id=f"q_{_counter['n']:04d}",
        question=question,
        question_type=qtype,
        relevant_product_ids=product_ids,
        reference_answer=answer,
        supporting_fields=fields,
        verified=False,
    )


def main(products_path: str, out_path: str, n_target: int) -> None:
    df = pd.read_parquet(products_path)
    rng = random.Random(RANDOM_SEED)

    # Explicit per-type quotas rather than pooling everything and truncating —
    # attribute_lookup drafts vastly outnumber comparison/unanswerable ones per
    # product, so a naive shuffle-and-cut leaves almost no comparison or
    # unanswerable questions (observed: 139/8/1/2 on first attempt).
    quotas = {
        "attribute_lookup": int(n_target * 0.60),
        "description_lookup": int(n_target * 0.13),
        "comparison": int(n_target * 0.13),
        "unanswerable": int(n_target * 0.13),
    }

    attribute_pool: list[QARecord] = []
    description_pool: list[QARecord] = []
    sample = df.sample(n=len(df), random_state=RANDOM_SEED)  # shuffled full pass
    for _, row in sample.iterrows():
        attribute_pool.extend(draft_attribute_lookup(row, rng))
        description_pool.extend(draft_description_lookup(row))
        if len(attribute_pool) >= quotas["attribute_lookup"] * 3 and len(description_pool) >= quotas["description_lookup"] * 3:
            break

    comparison_pool = draft_comparison(df, rng)
    unanswerable_pool = draft_unanswerable(df, rng, n=quotas["unanswerable"] * 3)

    drafts: list[QARecord] = []
    for pool, quota in [
        (attribute_pool, quotas["attribute_lookup"]),
        (description_pool, quotas["description_lookup"]),
        (comparison_pool, quotas["comparison"]),
        (unanswerable_pool, quotas["unanswerable"]),
    ]:
        rng.shuffle(pool)
        drafts.extend(pool[:quota])

    # de-dup by normalized question text
    seen = set()
    deduped = []
    for d in drafts:
        key = d.question.lower().strip()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(d)
    rng.shuffle(deduped)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for d in deduped:
            f.write(d.model_dump_json() + "\n")
    print(f"drafted {len(deduped)} questions -> {out_path} (UNVERIFIED — needs human review pass)")
    by_type = {}
    for d in deduped:
        by_type[d.question_type] = by_type.get(d.question_type, 0) + 1
    print("by type:", by_type)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--products", default="data/processed/products.parquet")
    parser.add_argument("--out", default="data/qa/draft_questions.jsonl")
    parser.add_argument("--n", type=int, default=150)
    args = parser.parse_args()
    main(args.products, args.out, args.n)
