"""Phase 1/5 deliverable: corpus_whole.jsonl, corpus_field.jsonl, corpus_fixed128.jsonl

Builds all three chunking-strategy document sets from the same products.parquet
so the later chunking experiment (Section 5) holds the product subset constant.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from catalograg.chunking.field_based import build_field_chunks
from catalograg.chunking.fixed_length import build_fixed_length_chunks
from catalograg.chunking.whole_product import build_whole_product_chunks
from catalograg.data.schema import ChunkRecord


def write_jsonl(chunks: list[ChunkRecord], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(chunk.model_dump_json() + "\n")
    print(f"wrote {len(chunks)} chunks -> {path}")


def main(products_path: str, out_dir: str) -> None:
    df = pd.read_parquet(products_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    write_jsonl(build_whole_product_chunks(df), out / "corpus_whole.jsonl")
    write_jsonl(build_field_chunks(df), out / "corpus_field.jsonl")
    write_jsonl(build_fixed_length_chunks(df, chunk_size=128, overlap=20), out / "corpus_fixed128.jsonl")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--products", default="data/processed/products.parquet")
    parser.add_argument("--out-dir", default="data/processed")
    args = parser.parse_args()
    main(args.products, args.out_dir)
