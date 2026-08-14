import pandas as pd

from askaboutproducts.data.schema import ChunkRecord


def _present(row: pd.Series, col: str) -> bool:
    value = row.get(col)
    return value is not None and not (isinstance(value, float) and pd.isna(value))


def build_field_chunks(df: pd.DataFrame) -> list[ChunkRecord]:
    """Strategy B: each product yields up to three chunks (title/brand,
    specifications, description) so a query can match the specific field it is
    asking about instead of the whole product blob."""
    chunks = []
    for _, row in df.iterrows():
        pid = row["product_id"]

        title_lines = [f"Title: {row['title']}"]
        title_fields = ["title"]
        if _present(row, "brand"):
            title_lines.append(f"Brand: {row['brand']}")
            title_fields.append("brand")
        chunks.append(
            ChunkRecord(
                chunk_id=f"{pid}::title_brand",
                product_id=pid,
                chunking_strategy="field_based",
                field_names=title_fields,
                text="\n".join(title_lines),
            )
        )

        spec_fields = []
        spec_lines = []
        for col, label in [
            ("color", "Color"), ("size", "Size"), ("model", "Model"),
            ("material", "Material"), ("price", "Price"), ("category", "Category"),
        ]:
            if _present(row, col):
                spec_lines.append(f"{label}: {row[col]}")
                spec_fields.append(col)
        if spec_lines:
            chunks.append(
                ChunkRecord(
                    chunk_id=f"{pid}::specifications",
                    product_id=pid,
                    chunking_strategy="field_based",
                    field_names=spec_fields,
                    text="\n".join(spec_lines),
                )
            )

        if _present(row, "desc"):
            chunks.append(
                ChunkRecord(
                    chunk_id=f"{pid}::description",
                    product_id=pid,
                    chunking_strategy="field_based",
                    field_names=["desc"],
                    text=str(row["desc"]),
                )
            )
    return chunks
