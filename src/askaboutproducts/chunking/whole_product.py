import pandas as pd

from askaboutproducts.data.schema import ChunkRecord

FIELD_LABELS = [
    ("title", "Title"),
    ("brand", "Brand"),
    ("price", "Price"),
    ("color", "Color"),
    ("size", "Size"),
    ("model", "Model"),
    ("material", "Material"),
    ("category", "Category"),
]


def render_whole_product_text(row: pd.Series) -> str:
    lines = []
    for col, label in FIELD_LABELS:
        value = row.get(col)
        if value is None or (isinstance(value, float) and pd.isna(value)):
            continue
        lines.append(f"{label}: {value}")
    desc = row.get("desc")
    if desc is not None and not (isinstance(desc, float) and pd.isna(desc)):
        lines.append(f"Description: {desc}")
    return "\n".join(lines)


def build_whole_product_chunks(df: pd.DataFrame) -> list[ChunkRecord]:
    """Strategy A: one product = one retrievable document."""
    chunks = []
    for _, row in df.iterrows():
        text = render_whole_product_text(row)
        chunks.append(
            ChunkRecord(
                chunk_id=row["product_id"],
                product_id=row["product_id"],
                chunking_strategy="whole_product",
                field_names=[col for col, _ in FIELD_LABELS] + ["desc"],
                text=text,
            )
        )
    return chunks
