"""Exports the drafted QA set to a CSV for the human verification pass
(Section 10: "manually verify every final test question" — this step cannot
be automated, since catching hallucinated or ambiguous synthetic questions is
exactly what verification exists to check).

Reviewer workflow: open the CSV, put OK / EDIT / REJECT in the `verdict`
column (fix the question/answer text directly in-cell for EDIT), save, then
run `scripts/apply_qa_review.py` to write the verified/locked JSONL sets.
"""
import argparse
import csv
import json


def main(in_path: str, out_csv: str) -> None:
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
    args = parser.parse_args()
    main(args.in_path, args.out)
