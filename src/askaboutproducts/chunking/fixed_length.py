import pandas as pd

from askaboutproducts.chunking.whole_product import render_whole_product_text
from askaboutproducts.data.schema import ChunkRecord

DEFAULT_TOKENIZER_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _get_tokenizer(model_name: str = DEFAULT_TOKENIZER_MODEL):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_name)


def _split_tokens(text: str, tokenizer, chunk_size: int, overlap: int) -> list[str]:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if not ids:
        return []
    step = chunk_size - overlap
    spans = []
    for start in range(0, len(ids), step):
        span_ids = ids[start : start + chunk_size]
        spans.append(tokenizer.decode(span_ids, skip_special_tokens=True))
        if start + chunk_size >= len(ids):
            break
    return spans


def build_fixed_length_chunks(
    df: pd.DataFrame, chunk_size: int = 128, overlap: int = 20, tokenizer=None
) -> list[ChunkRecord]:
    """Strategy C: concatenate product fields, split into fixed-size token
    chunks with overlap. The generic-chunking baseline the two structured
    strategies are measured against."""
    if tokenizer is None:
        tokenizer = _get_tokenizer()

    chunks = []
    for _, row in df.iterrows():
        pid = row["product_id"]
        full_text = render_whole_product_text(row)
        spans = _split_tokens(full_text, tokenizer, chunk_size, overlap)
        for i, span in enumerate(spans):
            chunks.append(
                ChunkRecord(
                    chunk_id=f"{pid}::fixed{i}",
                    product_id=pid,
                    chunking_strategy="fixed_length",
                    field_names=["all"],
                    text=span,
                )
            )
    return chunks
