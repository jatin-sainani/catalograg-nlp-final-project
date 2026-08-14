import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from askaboutproducts.retrieval.bm25 import BM25Retriever

SANITY_QUERIES = [
    "wireless bluetooth headphones",
    "black kitchen mug",
    "kids toy set",
    "phone case for iphone",
    "stainless steel water bottle",
]


def main(chunks_path: str, out_path: str, k1: float, b: float) -> None:
    retriever = BM25Retriever.from_jsonl(chunks_path, k1=k1, b=b)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    retriever.save(out_path)
    print(f"built BM25 index over {len(retriever.chunks)} chunks (k1={k1}, b={b}) -> {out_path}")

    for q in SANITY_QUERIES:
        results = retriever.retrieve(q, k=3)
        print(f"\nQ: {q}")
        for r in results:
            print(f"  [{r.score:6.2f}] {r.product_id}  {r.text[:70]!r}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", default="data/processed/corpus_whole.jsonl")
    parser.add_argument("--out", default="indexes/bm25/whole.pkl")
    parser.add_argument("--k1", type=float, default=1.2)
    parser.add_argument("--b", type=float, default=0.6)
    args = parser.parse_args()
    main(args.chunks, args.out, args.k1, args.b)
