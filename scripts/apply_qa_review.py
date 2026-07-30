"""Applies a completed review_sheet.csv (see export_qa_for_review.py) back onto
the draft questions: REJECT rows are dropped, EDIT rows take the edited
question/reference_answer text, OK rows pass through unchanged. Output is
marked verified=True and is what split_qa.py should be run on to produce the
locked dev/test sets.
"""
import argparse
import csv
import json


def main(drafts_path: str, review_csv: str, out_path: str) -> None:
    with open(drafts_path, encoding="utf-8") as f:
        drafts = {json.loads(line)["question_id"]: json.loads(line) for line in f}

    with open(review_csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    kept = []
    n_rejected = n_edited = n_unreviewed = 0
    for row in rows:
        q = drafts[row["question_id"]]
        verdict = row["verdict"].strip().upper()
        if verdict == "REJECT":
            n_rejected += 1
            continue
        if verdict == "EDIT":
            q["question"] = row["question"]
            q["reference_answer"] = row["reference_answer"]
            n_edited += 1
        elif verdict != "OK":
            n_unreviewed += 1
            continue  # blank/unrecognized verdict — not yet reviewed, exclude from locked set
        q["verified"] = True
        kept.append(q)

    with open(out_path, "w", encoding="utf-8") as f:
        for q in kept:
            f.write(json.dumps(q) + "\n")

    print(f"kept {len(kept)} (edited={n_edited}, rejected={n_rejected}, unreviewed/excluded={n_unreviewed}) -> {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--drafts", default="data/qa/draft_questions.jsonl")
    parser.add_argument("--review-csv", default="data/qa/review_sheet.csv")
    parser.add_argument("--out", default="data/qa/verified_questions.jsonl")
    args = parser.parse_args()
    main(args.drafts, args.review_csv, args.out)
