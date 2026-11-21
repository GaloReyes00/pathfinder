"""Run the PathFinder evaluation and save the results.

From the repo root:
    python eval/run_eval.py                 # prints the summary, writes eval/results.csv
    python eval/run_eval.py --out my.csv    # write somewhere else
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pathfinder.evaluation import format_summary, run_evaluation, write_csv  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Evaluate PathFinder (and the LLM-only baseline when it exists).")
    parser.add_argument("--out", default=str(ROOT / "eval" / "results.csv"), help="where to save the CSV")
    args = parser.parse_args()

    rows = run_evaluation()
    path = write_csv(rows, args.out)
    print(format_summary(rows))
    print(f"\nSaved {len(rows)} rows to {path}")


if __name__ == "__main__":
    main()
