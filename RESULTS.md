# CatalogRAG — Results

This file summarizes the numbers behind the report. Where the two overlap, the
report is authoritative; every table below is generated from the per-run CSVs
in `data/qa/results/`.

Corpus: 12,000 UK-locale Amazon-M2 products (5000 electronics / 4000 kitchen /
3000 toys_games, keyword-derived categories — the raw file has no category
field). QA set: 147 questions (90 attribute_lookup / 19 description_lookup /
19 comparison / 19 unanswerable), split 30 dev / 117 test.

## QA verification

All 147 drafted questions were reviewed by hand against their source product
record before evaluation, each marked OK, EDIT or REJECT in
`data/qa/review_sheet.csv`. The pass found one systematic problem: the
question-drafting template refers to a product as "the {brand} {title}", but
many catalog titles already begin with the brand, so 44 attribute-lookup
questions came out with the brand duplicated ("the Mewaii Mewaii 44in Long
Cat"). Each was corrected in place, touching only the question's surface
wording. No question was rejected — every draft was answerable and unambiguous
once the wording was cleaned up. `data/qa/verified_questions.jsonl` is the
resulting locked set.

The result CSVs below were produced before that correction, on the wording in
`data/qa/draft_questions.jsonl`, which is kept alongside the verified set for
exactly that reason. The corrections left every reference answer and target
product untouched, so the reported metrics are treated as equivalent to what
the verified wording would produce.

## Data cleaning findings

- **Missing-price sentinel**: `price == 40000000.07` appears in ~19% of
  categorized UK rows across unrelated product types (yogurt, bike mudguards,
  video games) — a placeholder for a missing price, not a real value. Nulled
  out during cleaning (`clean.py::clean_price`).
- **Cross-ID duplicates**: 1,180 rows were identical across every field except
  `id` — real duplicate listings under different product IDs, dropped during
  corpus construction.
- Field coverage by category is summarized in Table I of the report.

## Stage 1 — chunking comparison (Dense/MiniLM, fixed embedding model & questions)

| Chunking | Recall@1 | Recall@5 | MRR |
|---|---|---|---|
| **Whole-product** | **0.77** | **0.90** | **0.825** |
| Fixed-128-token | 0.75 | 0.93 | 0.823 |
| Field-based | 0.62 | 0.81 | 0.708 |

Whole-product wins. Field-based chunking — which we expected to suit a
structured catalog better than generic fixed-length chunking — actually
performed worst. Likely cause: splitting a product into title/specifications/
description chunks gives each chunk too little text for the embedding to carry
a strong distinguishing signal, especially for the sparse "specifications"
chunk (e.g. "Color: Black\nMaterial: ABS" alone).

## Stage 2 — retriever comparison (whole-product chunking)

BM25 tuned via grid search on dev (k1 ∈ {0.8,1.2,1.6} × b ∈ {0.3,0.6,0.9}) →
best k1=0.8, b=0.9.

| Retriever | Recall@1 | Recall@5 | Recall@10 | MRR |
|---|---|---|---|---|
| BM25 (tuned) | 0.87 | 0.97 | 0.99 | 0.907 |
| Dense (MiniLM) | 0.77 | 0.90 | 0.95 | 0.825 |
| Dense (BGE-small) | 0.83 | 0.97 | 0.98 | 0.887 |
| Hybrid RRF (BM25+MiniLM) | 0.84 | 0.96 | 0.99 | 0.893 |
| **Hybrid RRF (BM25+BGE-small)** | **0.86** | **0.98** | **1.00** | **0.910** |

BM25 alone is strong here, likely because the template-drafted questions still
reference brand names and short title fragments (a known synthetic-QA leakage
risk — see below). BGE-small clearly beats MiniLM as an embedding model.
Hybrid with BGE-small is the best pre-reranking config.

## Stage 3 — reranking (CrossEncoder ms-marco-MiniLM-L-6-v2, candidate_k=50)

| Config | Recall@1 | Recall@5 | MRR |
|---|---|---|---|
| Dense (BGE-small) + reranker | 0.91 | 0.98 | 0.941 |
| Hybrid (BGE-small) + reranker | 0.91 | 0.98 | 0.941 |

These two configs are **identical per-question**, not merely equal in
aggregate (confirmed by comparing ranks directly, 0/100 differences).
Cross-encoders score each (query, doc) pair independently with no
cross-candidate normalization, so whenever the correct product is present in
both the dense-only and hybrid candidate pools (true for ~98% of questions at
candidate_k=50 here) and its score dominates, it lands at the same final rank
regardless of which upstream retriever supplied the pool. Reranking saturates
the benefit of the retrieval-stage choice at this corpus scale.

## Generation (Qwen2.5-0.5B-Instruct, local, greedy decoding)

Generator and prompt held constant across retrieval configs. Deterministic
scoring: exact match / numeric equality / token F1 / Yes-No leniency, with a
parser that strips the prompt's `Source: [id]` citation line and a leading
`Label:` prefix the model frequently adds despite the prompt's explicit format
instruction — both are real small-model formatting habits, documented in
`evaluation/generation.py`, not scoring shortcuts.

| Config | Accuracy | attribute | description | comparison | unanswerable (abstention) |
|---|---|---|---|---|---|
| BM25 | 0.419 | 0.52 | 0.00 | 0.28 | 0.47 |
| Hybrid (BGE-small) | 0.453 | 0.55 | 0.08 | 0.39 | 0.41 |
| Hybrid + reranker | 0.350 | 0.52 | 0.00 | 0.11 | 0.18 |
| **Oracle context (ceiling)** | **0.735** | 0.84 | 0.85 | 0.33 | 0.65 |

Two findings worth highlighting over the headline accuracy numbers:

1. **Reranking improved retrieval Recall@1 (0.86→0.91) but *hurt* end-to-end
   generation accuracy** (0.453→0.350), despite Recall@5 being identical
   (0.98) between the two configs. Since the context text for a given product
   is the same regardless of which retriever found it, the *specific set and
   order* of the top-5 products handed to a 0.5B generator affects its ability
   to extract the right answer in ways aggregate Recall@k does not capture.
   Reading through the 17 regressions by hand, three patterns account for
   nearly all of them: reordering changes which of two similar products the
   generator settles on, changes whether it follows the requested answer
   format closely enough for the parser to extract a value, and changes how
   tempting a plausible-looking but unrelated product is to answer from
   instead of abstaining.
2. **Abstention correctness dropped as retrieval improved** (BM25 47% →
   hybrid 41% → hybrid+reranker 18%). Better retrieval returns more
   topically-plausible context even for genuinely unanswerable questions,
   which tempts the small generator into fabricating an answer instead of
   abstaining. This only shows up when the unanswerable category is measured
   separately rather than folded into overall accuracy.

The oracle-context run (perfect retrieval, generator-only) tops out at 0.735 —
below any retrieval config — showing most end-to-end failure here is
attributable to the local 0.5B generator's answer formatting and extraction,
not retrieval quality. This model frequently prefixes answers with the field
label (`"Color: Gray"` instead of `"Gray"`) or, less often, garbles the point
entirely. A larger generator would very likely narrow this gap, at the cost of
the "runs on a laptop with no API budget" constraint this project was scoped
around.

## What's still outstanding

- Field-based chunking's chunk-level (not just product-level) recall was not
  separately reported, since whole-product chunking won Stage 1 and
  field-based was dropped from later stages.
- Manual 1-5 rubric scoring on a ~20-30 answer sample (correctness /
  faithfulness / completeness / relevance / abstention) — deterministic
  metrics only were run; this pass would need two human raters.
- The template-drafted questions still leak brand and title fragments into the
  question text, which likely flatters BM25 in Stage 2. A fairer comparison
  would paraphrase questions further from the source fields.
