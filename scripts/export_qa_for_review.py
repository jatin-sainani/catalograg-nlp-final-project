"""Exports the drafted QA set to a CSV for the human verification pass. This
step cannot be automated: catching ambiguous or malformed synthetic questions
is exactly what the verification exists to check.

Reviewer workflow: open the CSV, put OK / EDIT / REJECT in the `verdict`
column (fix the question/answer text directly in-cell for EDIT), save, then
run `scripts/apply_qa_review.py` to write the verified/locked JSONL sets.
"""
import argparse
import csv
import json
from pathlib import Path


def main(in_path: str, out_csv: str, force: bool = False) -> None:
    # The completed sheet is the record of the review pass, so regenerating a
    # blank one over the top of it would silently discard that work.
    if Path(out_csv).exists() and not force:
        with open(out_csv, encoding="utf-8") as f:
            filled = sum(1 for row in csv.DictReader(f) if row.get("verdict", "").strip())
        if filled:
            print(f"{out_csv} already holds {filled} completed verdicts; leaving it alone.")
            print("Pass --force to discard them and regenerate a blank sheet.")
            return

    with open(in_path, encoding="utf-8") as f:
        questions = [json.loads(line) for line in f]

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "question_id", "question_type", "question", "reference_answer",
            "relevant_product_ids", "supporting_fields", "verdict", "notes",
        ])
        for q in questions:
            writer.writerow([
                q["question_id"], q["question_type"], q["question"], q["reference_answer"],
                ";".join(q["relevant_product_ids"]), ";".join(q.get("supporting_fields", [])),
                "", "",
            ])
    print(f"wrote {len(questions)} questions -> {out_csv}")
    print("Fill in `verdict` (OK / EDIT / REJECT) per row, edit question/reference_answer cells directly for EDIT, then run apply_qa_review.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-path", default="data/qa/draft_questions.jsonl")
    parser.add_argument("--out", default="data/qa/review_sheet.csv")
    parser.add_argument("--force", action="store_true", help="overwrite a review sheet that already has verdicts")
    args = parser.parse_args()
    main(args.in_path, args.out, force=args.force)
