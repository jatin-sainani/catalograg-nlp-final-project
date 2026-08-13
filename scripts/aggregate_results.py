"""Combines the per-run CSVs in data/qa/results/ into one comparison table
(rows=metric, columns=run) for the final writeup."""
import argparse
import csv
from pathlib import Path

import pandas as pd


def main(results_dir: str, out_path: str) -> None:
    series = {}
    # Only the per-stage retrieval runs share the metric/value shape; generation
    # results are per-question and the comparison table is this script's output.
    for path in sorted(Path(results_dir).glob("stage*.csv")):
        with open(path, encoding="utf-8") as f:
            rows = {r["metric"]: float(r["value"]) for r in csv.DictReader(f)}
        series[path.stem] = rows

    df = pd.DataFrame(series)
    print(df.to_string(float_format=lambda x: f"{x:.3f}"))
    df.to_csv(out_path)
    print(f"\nsaved {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="data/qa/results")
    parser.add_argument("--out", default="data/qa/results/comparison_table.csv")
    args = parser.parse_args()
    main(args.results_dir, args.out)
