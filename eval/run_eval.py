"""Run the PathFinder evaluation and save the results.

From the repo root:
    python eval/run_eval.py                 # prints the tables, writes eval/results.csv
                                            # and eval/skill_extraction.csv
    python eval/run_eval.py --out my.csv    # write somewhere else (the other CSVs go next to it)

The LLM parts need a Hugging Face token. Without one they are skipped, not scored as failures:
    export HF_TOKEN=hf_...                  # then run the command above
With a token it also runs the LLM-only baseline for every profile and scores the LLM skill
extractor on its own (eval/skill_extraction_llm.csv).
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pathfinder.evaluation import (  # noqa: E402
    EXTRACTION_FIELDS, extraction_scores, format_extraction, format_summary, llm_extractor,
    run_evaluation, write_csv,
)


def main():
    parser = argparse.ArgumentParser(description="Evaluate PathFinder (and the LLM-only baseline when it can run).")
    parser.add_argument("--out", default=str(ROOT / "eval" / "results.csv"), help="where to save the CSV")
    args = parser.parse_args()
    out = Path(args.out)

    if not os.getenv("HF_TOKEN"):
        print("HF_TOKEN is not set: the LLM-only baseline and LLM skill extraction are skipped.\n")

    rows = run_evaluation()
    path = write_csv(rows, out)
    print(format_summary(rows))
    print(f"\nSaved {len(rows)} rows to {path}")

    scores = extraction_scores()
    print("\n" + format_extraction(scores))
    if scores:
        extraction_path = write_csv(scores, out.with_name("skill_extraction.csv"), EXTRACTION_FIELDS)
        print(f"\nSaved {len(scores)} rows to {extraction_path}")

    llm = llm_extractor()
    if llm is not None:
        try:
            llm_scores = extraction_scores(extract=llm, strict=True)
        except Exception as error:
            print(f"\nLLM skill extraction: did not run ({type(error).__name__}: {error})")
        else:
            print("\n" + format_extraction(llm_scores, title="LLM skill extraction on its own (no keyword fallback)"))
            if llm_scores:
                llm_path = write_csv(llm_scores, out.with_name("skill_extraction_llm.csv"), EXTRACTION_FIELDS)
                print(f"\nSaved {len(llm_scores)} rows to {llm_path}")


if __name__ == "__main__":
    main()
