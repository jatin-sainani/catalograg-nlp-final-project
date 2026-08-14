# AskAboutProducts

Retrieval-augmented question answering over a 12,000-product subset of the
Amazon-M2 catalog. A shopper asks a specific factual question, for example
whether an item is waterproof or which of two items is cheaper, and the system
answers it directly from catalog fields instead of returning a list of
listings. When the catalog does not contain the answer, the system is supposed
to say so instead of guessing.

Everything runs locally on a CPU with no hosted API: BM25 and dense retrieval,
a cross-encoder reranker, and Qwen2.5-0.5B-Instruct as the generator. The
pipeline is built as a staged ablation, so each stage changes one variable and
is measured against the winner of the previous stage.

Retrieval reaches 0.91 Recall@1 with reranking on top of a hybrid BM25 and
dense retriever. Generation accuracy peaks at 0.453 without reranking and falls
to 0.350 with it, so the better retriever did not produce the better answers.
An oracle-context run, in which the generator receives the correct product
directly, reaches only 0.735, which places most of the remaining error on the
small local generator rather than on retrieval.

`AskAboutProducts_report.pdf` is the full write-up. `RESULTS.md` has the tables
and the analysis behind them.

## Quickstart

```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .

python demo.py
pytest
```

`demo.py` prints the evaluation results behind the reported tables, then builds
a BM25 index over the shipped corpus and runs live retrieval on sample test
questions, showing the rank at which the correct product was found. If
Qwen2.5-0.5B is already in the local Hugging Face cache it also generates
answers; otherwise it reports that it skipped the stage instead of starting a
1GB download. Use `--mode full` to opt into the download, or `--question "..."`
to ask something of your own.

There are two entry points. `demo.py` is the non-interactive run described
above and needs no downloads. The Streamlit app described below is for typing
questions and comparing retrieval configurations against each other in a
browser.

The test suite needs no corpus, no indexes and no network.

## What is included

The submission ships the cleaned corpus (`data/processed/`, about 32MB) and the
full QA set with every per-question result CSV (`data/qa/`), so the pipeline and
the demo run without any external download.

Two things are left out deliberately:

- The raw Amazon-M2 file `products_train.csv` (about 560MB). Only
  `scripts/build_corpus.py` needs it. Obtain it from the KDD Cup 2022 Amazon-M2
  dataset and place it at `kaggle/products_train.csv`.
- The FAISS indexes (about 150MB). `scripts/evaluate_retrieval.py` rebuilds and
  caches any index it needs on first use. BM25 is never persisted; it is
  rebuilt in memory per run, which takes under a second over 12,000 documents.

The git repository also ignores `data/processed/`, so a fresh clone needs
`build_corpus.py` and `build_chunks.py` before the live stages will run. The
submission zip includes it.

## Layout

```
src/askaboutproducts/  library code: chunking, retrieval, generation, evaluation
scripts/               one script per pipeline stage
configs/experiments    one JSON file per experiment configuration
data/qa/               the QA set and every per-question result CSV
app/                   interactive Streamlit demo
tests/                 unit tests
demo.py                standalone entry point
```

## Reproducing the pipeline

```
# 1. Build the cleaned corpus (needs kaggle/products_train.csv)
python scripts/build_corpus.py

# 2. Build the three chunking strategies
python scripts/build_chunks.py

# 3. (The QA set is provided in data/qa/; these steps only redo it)
python scripts/generate_qa.py
python scripts/export_qa_for_review.py
python scripts/apply_qa_review.py
python scripts/split_qa.py

# 4. Build retrieval indexes
python scripts/build_bm25_index.py --chunks data/processed/corpus_whole.jsonl --out indexes/bm25/whole.pkl
python scripts/build_dense_index.py --chunks data/processed/corpus_whole.jsonl --model-key bge-small --tag whole_bge-small

# 5. Evaluate retrieval and generation
python scripts/evaluate_retrieval.py --config configs/experiments/stage2_hybrid_bge.json
python scripts/evaluate_generation.py --config configs/experiments/stage2_hybrid_bge.json
python scripts/evaluate_generation.py --oracle

# 6. Aggregate every retrieval run into one table
python scripts/aggregate_results.py
```

Each evaluation writes to `data/qa/results/` under a name derived from its
config, so re-running a configuration regenerates the file its reported table
was built from.

One thing to expect when re-running a configuration: the stored CSVs were
produced on the pre-verification question wording, so a fresh run scores the
verified wording instead and a few numbers move slightly. BM25 Recall@5 goes
from 0.97 to 0.96, while Recall@1 is unchanged.
`tests/test_results_consistency.py` compares the CSVs against the reported
tables and will flag the difference, which is the behaviour it is meant to
have. Run `git checkout data/qa/results/` to restore the reported numbers.

The interactive demo is `streamlit run app/streamlit_app.py`, which compares
several configurations side by side for a typed question. It starts on the BM25
configuration, which needs no index and no embedding model, so the app is
usable straight away. Selecting a dense, hybrid or reranked configuration
downloads the relevant model weights from Hugging Face and builds its FAISS
index on first use, which takes a few minutes. Generating an answer pulls
Qwen2.5-0.5B the first time.

## A note on the QA set

All 147 questions were verified by hand before evaluation.
`data/qa/review_sheet.csv` is the record of that pass and `RESULTS.md`
describes what it found. The stored result CSVs were produced on the
pre-verification wording, which is preserved in
`data/qa/draft_questions.jsonl`. The corrections changed question wording only,
never a reference answer or a target product.

## Authors

Jatin Sainani and Shreyans Jain, CS 6120 Natural Language Processing,
Northeastern University. Per-member contributions are listed in the report.
