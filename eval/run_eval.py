"""Run the PathFinder evaluation and save the results.

From the repo root:
    python eval/run_eval.py                 # prints both tables, writes eval/results.csv
                                            # and eval/skill_extraction.csv
    python eval/run_eval.py --out my.csv    # write somewhere else (skill_extraction.csv goes next to it)
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pathfinder.evaluation import (  # noqa: E402
    EXTRACTION_FIELDS, extraction_scores, format_extraction, format_summary, run_evaluation, write_csv,
)


def main():
    parser = argparse.ArgumentParser(description="Evaluate PathFinder (and the LLM-only baseline when it exists).")
    parser.add_argument("--out", default=str(ROOT / "eval" / "results.csv"), help="where to save the CSV")
    args = parser.parse_args()

    rows = run_evaluation()
    path = write_csv(rows, args.out)
    print(format_summary(rows))
    print(f"\nSaved {len(rows)} rows to {path}")

    scores = extraction_scores()
    print("\n" + format_extraction(scores))
    if scores:
        extraction_path = write_csv(scores, Path(args.out).with_name("skill_extraction.csv"), EXTRACTION_FIELDS)
        print(f"\nSaved {len(scores)} rows to {extraction_path}")


if __name__ == "__main__":
    main()
