"""Run the PathFinder evaluation and save the results.

From the repo root:
    python eval/run_eval.py                 # prints the tables, writes eval/results.csv,
                                            # eval/skill_extraction.csv and eval/run_info.json
    python eval/run_eval.py --out my.csv    # write somewhere else (the other CSVs go next to it)
    python eval/run_eval.py --overwrite     # replace saved LLM-only plans even with no LLM set up

The LLM parts need a model to call. Without one they are skipped, not scored as failures.
Free route, any OpenAI-compatible API such as Groq (see pathfinder/llm.py):
    export PATHFINDER_LLM_BASE_URL=https://api.groq.com/openai/v1
    export PATHFINDER_LLM_MODEL=...         # python eval/check_llm.py lists the names
    read -s PATHFINDER_LLM_API_KEY && export PATHFINDER_LLM_API_KEY
Or Hugging Face, which needs paid Inference Providers credits:
    export HF_TOKEN=hf_...
With a model set up it also runs the LLM-only baseline for every profile and scores the LLM skill
extractor on its own (eval/skill_extraction_llm.csv).

The app's results tabs read these files. So when no model is set up and the results file already
holds LLM-only plans from an earlier run, that file is left alone unless you pass --overwrite.
"""
import argparse
import datetime
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pathfinder import report  # noqa: E402
from pathfinder.evaluation import (  # noqa: E402
    EXTRACTION_FIELDS, LLM_ONLY, extraction_scores, format_extraction, format_summary, llm_extractor,
    llm_ready, run_evaluation, write_csv,
)


def holds_llm_plans(path):
    """True when a saved results file has at least one plan the LLM-only baseline actually returned."""
    try:
        return any(row["system"] == LLM_ONLY and report.ran(row) for row in report.load_results(path))
    except (OSError, ValueError, KeyError):
        return False


def main():
    parser = argparse.ArgumentParser(description="Evaluate PathFinder (and the LLM-only baseline when it can run).")
    parser.add_argument("--out", default=str(ROOT / "eval" / "results.csv"), help="where to save the CSV")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace saved LLM-only plans even when no LLM is set up for this run")
    args = parser.parse_args()
    out = Path(args.out)

    model = llm_ready()
    if model:
        print(f"LLM for the baseline and LLM extraction: {model}\n", flush=True)
    else:
        print("No LLM is set up: the LLM-only baseline and LLM skill extraction are skipped.\n", flush=True)

    def progress(done, total):   # an LLM run takes minutes, so show that it is moving
        print(f"[eval] {done} of {total} profiles done", file=sys.stderr, flush=True)

    rows = run_evaluation(progress=progress if model else None)
    print(format_summary(rows))
    if not model and not args.overwrite and holds_llm_plans(out):
        print(f"\n{out} already holds LLM-only plans from an earlier run, and no LLM is set up now,\n"
              "so that file is left as it is. Pass --overwrite to replace it.")
    else:
        path = write_csv(rows, out)
        print(f"\nSaved {len(rows)} rows to {path}")
        # The app's results pages name the run they show: when it ran and which model was the baseline.
        today = datetime.date.today()
        info = {"date": f"{today:%B} {today.day}, {today.year}", "llm": model or None}
        out.with_name("run_info.json").write_text(json.dumps(info, indent=2) + "\n")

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
