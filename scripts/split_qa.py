"""Splits the human-verified QA set into dev (parameter/prompt tuning) and
test (one-time final reporting). The test set is used once, for final
reporting, and never for tuning.

The shuffle is seeded, so re-running this on the same input reproduces the
same split — the result CSVs in data/qa/results/ are keyed by question_id and
stay valid only as long as that holds.
"""
import argparse
import json
import random
from pathlib import Path

RANDOM_SEED = 42


def main(in_path: str, dev_path: str, test_path: str, n_dev: int) -> None:
    with open(in_path, encoding="utf-8") as f:
        questions = [json.loads(line) for line in f]

    rng = random.Random(RANDOM_SEED)
    rng.shuffle(questions)
    dev, test = questions[:n_dev], questions[n_dev:]

    for path, subset in [(dev_path, dev), (test_path, test)]:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for q in subset:
                f.write(json.dumps(q) + "\n")
        print(f"wrote {len(subset)} -> {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-path", default="data/qa/verified_questions.jsonl")
    parser.add_argument("--dev", default="data/qa/dev.jsonl")
    parser.add_argument("--test", default="data/qa/test.jsonl")
    parser.add_argument("--n-dev", type=int, default=30)
    args = parser.parse_args()
    main(args.in_path, args.dev, args.test, args.n_dev)
