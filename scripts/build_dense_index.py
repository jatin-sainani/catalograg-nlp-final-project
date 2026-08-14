import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from askaboutproducts.retrieval.dense import DenseRetriever

SANITY_QUERIES = [
    "earphones that connect without a cable",
    "black kitchen mug",
    "kids toy set",
    "phone case for iphone",
    "stainless steel water bottle",
]


def main(chunks_path: str, model_key: str, out_dir: str, tag: str) -> None:
    retriever = DenseRetriever.from_jsonl(chunks_path, model_key=model_key)
    out_dir_path = Path(out_dir)
    out_dir_path.mkdir(parents=True, exist_ok=True)
    index_path = out_dir_path / f"{tag}.index"
    meta_path = out_dir_path / f"{tag}.meta.pkl"
    retriever.save(str(index_path), str(meta_path))
    print(f"built dense index ({model_key}) over {len(retriever.chunks)} chunks -> {index_path}")

    for q in SANITY_QUERIES:
        results = retriever.retrieve(q, k=3)
        print(f"\nQ: {q}")
        for r in results:
            print(f"  [{r.score:.3f}] {r.product_id}  {r.text[:70]!r}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", default="data/processed/corpus_whole.jsonl")
    parser.add_argument("--model-key", default="minilm", choices=["minilm", "bge-small"])
    parser.add_argument("--out-dir", default="indexes/faiss")
    parser.add_argument("--tag", default="whole_minilm")
    args = parser.parse_args()
    main(args.chunks, args.model_key, args.out_dir, args.tag)
