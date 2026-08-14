# AskAboutProducts: Results

This file summarizes the numbers behind the report. Where the two overlap the
report is authoritative; every table below is generated from the per-run CSVs
in `data/qa/results/`.

Corpus: 12,000 UK-locale Amazon-M2 products (5,000 electronics, 4,000 kitchen,
3,000 toys and games). Categories are derived by keyword matching on the title,
since the raw file has no category field. QA set: 147 questions (90 attribute
lookup, 19 description lookup, 19 comparison, 19 unanswerable), split into 30
dev and 117 test.

## QA verification

All 147 drafted questions were reviewed by hand against their source product
record, each marked OK, EDIT or REJECT in
`data/qa/review_sheet.csv`. The pass found one systematic problem. The
question-drafting template refers to a product as "the {brand} {title}", but
many catalog titles already begin with the brand, so 44 attribute-lookup
questions came out with the brand duplicated, for example "the Mewaii Mewaii
44in Long Cat". Each of the 44 was corrected in place, touching only the
question's surface wording. No question was rejected, since every draft was
answerable and unambiguous once the wording was cleaned up. The resulting
locked set is `data/qa/verified_questions.jsonl`.

The review ran after the evaluation runs. The result CSVs below were produced
before the correction, on the wording in `data/qa/draft_questions.jsonl`, which
is kept alongside the verified set for that reason. The corrections left every
reference answer and target product untouched, but question wording is an input
to both retrieval and generation, and the pipeline was not re-run on the
corrected set. Every number below is a result on the drafted wording rather than
on the verified wording.

## Data cleaning findings

- Missing-price sentinel: `price == 40000000.07` appears on about 19% of
  categorized UK rows, across unrelated product types including yogurt, bike
  mudguards and video games. It is a placeholder for a missing price rather
  than a real value, and is nulled out during cleaning
  (`clean.py::clean_price`).
- Cross-ID duplicates: 1,180 rows were identical across every field except
  `id`, which indicates the same listing entered twice under different product
  IDs. These are dropped during corpus construction.
- Field coverage by category is summarized in Table I of the report.

## Stage 1: chunking comparison

Dense retrieval with MiniLM, holding the embedding model and the questions
fixed.

| Chunking | Recall@1 | Recall@5 | MRR |
|---|---|---|---|
| **Whole-product** | **0.77** | **0.90** | **0.825** |
| Fixed-128-token | 0.75 | 0.93 | 0.823 |
| Field-based | 0.62 | 0.81 | 0.708 |

Whole-product chunking won, which surprised us. We had expected field-based
chunking to suit a structured catalog better than generic fixed-length
chunking, and it performed worst instead. The likely cause is that splitting a
product into title, specification and description chunks leaves each chunk with
too little text for the embedding to carry a distinguishing signal. This is
clearest for the sparse specification chunk, which can be as short as
"Color: Black, Material: ABS".

## Stage 2: retriever comparison

Whole-product chunking throughout. BM25 was tuned by grid search on the dev
split (k1 in {0.8, 1.2, 1.6}, b in {0.3, 0.6, 0.9}), giving k1 = 0.8, b = 0.9.

| Retriever | Recall@1 | Recall@5 | Recall@10 | MRR |
|---|---|---|---|---|
| BM25 (tuned) | 0.87 | 0.97 | 0.99 | 0.907 |
| Dense (MiniLM) | 0.77 | 0.90 | 0.95 | 0.825 |
| Dense (BGE-small) | 0.83 | 0.97 | 0.98 | 0.887 |
| Hybrid RRF (BM25+MiniLM) | 0.84 | 0.96 | 0.99 | 0.893 |
| **Hybrid RRF (BM25+BGE-small)** | **0.86** | **0.98** | **1.00** | **0.910** |

BM25 alone did surprisingly well. We think this is partly a property of the
questions: the template-drafted questions reuse brand names and short title
fragments, which is a known leakage risk in synthetic QA and a limitation the
report discusses in Section VI-D. BGE-small was a clear improvement over MiniLM
as an embedding model, and hybrid RRF with BGE-small was the best configuration
before reranking.

## Stage 3: reranking

CrossEncoder ms-marco-MiniLM-L-6-v2 over the top 50 candidates.

| Config | Recall@1 | Recall@5 | MRR |
|---|---|---|---|
| Dense (BGE-small) + reranker | 0.91 | 0.98 | 0.941 |
| Hybrid (BGE-small) + reranker | 0.91 | 0.98 | 0.941 |

These two configurations are identical per question rather than merely equal in
aggregate, which we confirmed by comparing individual ranks and finding zero
differences across the 100 questions. A cross-encoder scores each query and
document pair independently, with no normalization across candidates. So as
long as the correct product appears in both the dense-only and the hybrid
candidate pool, which holds for about 98% of questions at candidate_k = 50, and
its score dominates, it lands at the same final rank regardless of which
retriever supplied the pool. At this corpus scale reranking saturates whatever
benefit the retrieval-stage choice provided.

## Generation

Qwen2.5-0.5B-Instruct, running locally with greedy decoding. The generator and
the prompt are held constant across retrieval configurations. Scoring is
deterministic and chosen per question type: exact match, numeric equality,
token F1, and a leniency rule for yes/no answers. The parser strips the
prompt's `Source: [id]` citation line and a leading `Label:` prefix that the
model adds frequently despite the explicit format instruction. Both behaviours
are documented in `evaluation/generation.py`; they account for real formatting
habits of a small model rather than relaxing the correctness criteria.

| Config | Accuracy | attribute | description | comparison | unanswerable (abstention) |
|---|---|---|---|---|---|
| BM25 | 0.419 | 0.52 | 0.00 | 0.28 | 0.47 |
| Hybrid (BGE-small) | 0.453 | 0.55 | 0.08 | 0.39 | 0.41 |
| Hybrid + reranker | 0.350 | 0.52 | 0.00 | 0.11 | 0.18 |
| **Oracle context (ceiling)** | **0.735** | 0.84 | 0.85 | 0.33 | 0.65 |

Two findings stand out above the headline accuracy numbers.

**Reranking improved retrieval and hurt generation.** Recall@1 rose from 0.86
to 0.91 while end-to-end generation accuracy fell from 0.453 to 0.350, even
though Recall@5 was identical at 0.98 between the two configurations. The
context text for a given product is the same regardless of which retriever
found it, so the aggregate metric cannot explain this by itself. Comparing the
two runs question by question, 17 questions were answered correctly before
reranking and incorrectly after, and 5 moved the other way. Reading those 17 by
hand, three patterns account for nearly all of them: reordering changes which
of two similar products the generator settles on; it changes whether the model
follows the requested answer format closely enough for the parser to extract a
value; and it changes how tempting a plausible but unrelated product is to
answer from instead of abstaining.

**Abstention got worse as retrieval got better.** Correct abstention on
unanswerable questions fell from 47% with BM25 to 41% with hybrid retrieval and
to 18% once reranking was added. Better retrieval surfaces more topically
plausible context even when the catalog genuinely has no answer, which appears
to tempt the small generator into fabricating one instead of admitting that it
does not know. The effect is only visible when the unanswerable category is
measured separately instead of being folded into overall accuracy.

The oracle-context run, which hands the generator the correct product with no
retrieval involved, reaches only 0.735. That is below every retrieval
configuration in the retrieval tables and well short of what a perfect
retrieval ceiling might suggest, which places most of the remaining end-to-end
error on the generator's answer formatting and extraction rather than on
retrieval quality. The model often prefixes an answer with the field label,
producing "Color: Gray" where "Gray" was expected, and less often echoes the
bracketed product ID in place of the requested value. A larger generator would
likely narrow this gap, at the cost of the constraint this project was scoped
around, which was to run on a laptop with no API budget.
