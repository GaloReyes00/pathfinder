"""Tests for pathfinder/evaluation.py. Run from the repo root with: python -m pytest -q

Most tests use the made-up TEST courses plus tiny stand-ins for skill extraction and course
scoring, so they do not depend on the AI modules. The last tests run on the real data.
"""
import csv
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("ortools")

from pathfinder.evaluation import (  # noqa: E402
    ALL, EXTRACTION_FIELDS, FIELDS, LLM_ONLY, NOT_RUN, PATHFINDER, extraction_scores, format_extraction,
    format_summary, gold_coverage, llm_extractor, llm_ready, load_course_skills, load_gold_skills,
    load_postings, load_profiles, posting_for, run_evaluation, skill_coverage, summarize, write_csv,
)
from pathfinder.planner import build_plan  # noqa: E402
from pathfinder.validator import load_courses, load_requirements  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
COURSES = load_courses(Path(__file__).parent / "sample_courses.json")
DEGREE = {
    "required": ["TEST 101", "TEST 201", "TEST 301", "TEST 400"],
    "electives": ["TEST 350", "TEST 360"],
    "elective_units": 3,
}
SKILL_TO_COURSES = {"ml": ["TEST 350"], "web": ["TEST 360"], "algorithms": ["TEST 301"]}
STUDENT = {"id": "T1", "completed": [], "max_units": 9, "semesters": 6, "target_role": "ML Engineer", "interests": "ml"}


def fake_extract(text):
    return [part.strip() for part in text.split(",") if part.strip()]


def fake_score(skills):
    """Same shape as score_courses(): a list of {"course_id", "score"} dicts."""
    results = []
    for course_id in COURSES:
        hits = sum(1 for skill in skills if course_id in SKILL_TO_COURSES.get(skill, []))
        results.append({"course_id": course_id, "score": hits / len(skills) if skills else 0.0})
    return results


def evaluate(baseline=None, student=STUDENT, posting="ml, cloud"):
    return run_evaluation(
        profiles=[student], postings={"ML Engineer": posting}, baseline=baseline,
        extract=fake_extract, score=fake_score, courses=COURSES, requirements=DEGREE,
    )


# --- skill coverage ------------------------------------------------------------

def test_skill_is_covered_when_a_planned_course_matches_it():
    covered, coverage = skill_coverage([["TEST 101"], ["TEST 350"]], ["ml", "web"], fake_score)
    assert covered == ["ml"] and coverage == 0.5


def test_coverage_is_zero_without_skills_or_matches():
    assert skill_coverage([["TEST 350"]], [], fake_score) == ([], 0.0)
    assert skill_coverage([["TEST 101"]], ["ml"], fake_score) == ([], 0.0)


# --- job postings --------------------------------------------------------------

def test_posting_is_matched_on_target_role_ignoring_case():
    assert posting_for(STUDENT, {"ml engineer": "the posting"}) == "the posting"


def test_interests_stand_in_when_no_posting_is_on_file():
    assert posting_for(STUDENT, {}) == "ML Engineer. ml"


def test_missing_files_load_as_empty(tmp_path):
    assert load_postings(tmp_path / "none.json") == {}
    assert load_profiles(tmp_path / "none.json") == []


# --- PathFinder rows -----------------------------------------------------------

def test_pathfinder_row_is_valid_and_reports_coverage():
    rows = evaluate()
    assert [row["system"] for row in rows] == [PATHFINDER]
    row = rows[0]
    assert row["valid"] is True and row["violations"] == 0 and row["produced_plan"] is True
    assert row["skills"] == 2 and row["covered_skills"] == "ml" and row["skill_coverage"] == 0.5
    assert row["semesters"] == 4 and row["units"] == 19
    assert set(row) == set(FIELDS)


def test_pathfinder_without_a_possible_plan_counts_as_invalid():
    row = evaluate(student={**STUDENT, "semesters": 1})[0]
    assert row["produced_plan"] is False and row["valid"] is False and row["violation_types"] == "no_plan"


# --- baseline rows -------------------------------------------------------------

def test_baseline_with_broken_rules_is_reported_invalid():
    rows = evaluate(baseline=lambda profile, text: [["TEST 400", "TEST 350"]])
    row = next(r for r in rows if r["system"] == LLM_ONLY)
    assert row["valid"] is False and row["violations"] >= 2
    assert "prereq" in row["violation_types"] and "requirement" in row["violation_types"]
    assert row["covered_skills"] == "ml"  # coverage is still measured for an invalid plan


def test_baseline_that_never_answers_is_left_out_of_the_comparison():
    """No token, no network, a rate limit: that says nothing about the model, so it is not a failed plan."""
    def no_answer(profile, text):
        raise RuntimeError("HF_TOKEN is not set.")
    rows = evaluate(baseline=no_answer)
    row = next(r for r in rows if r["system"] == LLM_ONLY)
    assert row["produced_plan"] is False and row["violation_types"] == NOT_RUN
    assert "HF_TOKEN is not set" in row["note"]
    assert summarize(rows)[LLM_ONLY] == {"profiles": 0, "not_run": 1, "reason": "RuntimeError: HF_TOKEN is not set."}
    text = format_summary(rows)
    assert "not evaluated" in text and "HF_TOKEN is not set" in text and "100%" not in text


def test_baseline_with_an_unusable_answer_counts_as_invalid():
    """The model answered, but not with a plan (baseline.py raises ValueError): that is the model's failure."""
    def bad_answer(profile, text):
        raise ValueError("The baseline model did not return a JSON list of semesters.")
    rows = evaluate(baseline=bad_answer)
    row = next(r for r in rows if r["system"] == LLM_ONLY)
    assert row["produced_plan"] is False and row["valid"] is False and row["violation_types"] == "malformed_output"
    assert summarize(rows)[LLM_ONLY]["invalid_plans_pct"] == 100.0


def test_baseline_with_malformed_output_counts_as_invalid():
    row = next(r for r in evaluate(baseline=lambda profile, text: "TEST 101, TEST 201") if r["system"] == LLM_ONLY)
    assert row["produced_plan"] is False and row["violation_types"] == "malformed_output"


def test_profiles_the_baseline_missed_are_counted_separately():
    second = dict(STUDENT, id="S2")

    def flaky(profile, text):
        if profile["id"] == "S2":
            raise ConnectionError("rate limit")
        return [["TEST 400"]]
    rows = run_evaluation(
        profiles=[STUDENT, second], postings={"ML Engineer": "ml, cloud"}, baseline=flaky,
        extract=fake_extract, score=fake_score, courses=COURSES, requirements=DEGREE,
    )
    stats = summarize(rows)[LLM_ONLY]
    assert stats["profiles"] == 1 and stats["not_run"] == 1 and stats["invalid_plans"] == 1
    assert "1 more profiles are left out" in format_summary(rows)
    assert "not_run" not in summarize(rows)[PATHFINDER]


def test_a_valid_baseline_plan_is_reported_valid():
    def copy_pathfinder(profile, text):
        return build_plan(profile, courses=COURSES, requirements=DEGREE)
    row = next(r for r in evaluate(baseline=copy_pathfinder) if r["system"] == LLM_ONLY)
    assert row["valid"] is True


# --- summary and output --------------------------------------------------------

def test_summary_compares_the_two_systems():
    rows = evaluate(baseline=lambda profile, text: [["TEST 400"]])
    summary = summarize(rows)
    assert summary[PATHFINDER] == {
        "profiles": 1, "invalid_plans": 0, "invalid_plans_pct": 0.0, "avg_violations": 0.0,
        "avg_skill_coverage_pct": 50.0,
    }
    assert summary[LLM_ONLY]["invalid_plans_pct"] == 100.0
    text = format_summary(rows)
    assert "pathfinder" in text and "llm_only" in text and "not evaluated" not in text


def test_summary_says_when_the_baseline_is_missing():
    assert "not evaluated yet" in format_summary(evaluate())


def test_write_csv_saves_every_row(tmp_path):
    rows = evaluate(baseline=lambda profile, text: [["TEST 400"]])
    path = write_csv(rows, tmp_path / "out" / "results.csv")
    saved = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
    assert len(saved) == 2 and saved[0]["system"] == PATHFINDER and list(saved[0]) == FIELDS


# --- gold coverage (hand labels) ------------------------------------------------

GOLD = {"ML Engineer": ["ML", "cloud", "algorithms"]}
TAUGHT = {"TEST 350": ["ml"], "TEST 301": ["algorithms"], "TEST 360": ["web"]}


def test_gold_coverage_counts_skills_a_planned_course_is_labeled_as_teaching():
    covered, coverage = gold_coverage([["TEST 101"], ["test350"]], ["ML", "cloud"], TAUGHT)
    assert covered == ["ML"] and coverage == 0.5


def test_gold_coverage_is_zero_without_labels():
    assert gold_coverage([["TEST 350"]], [], TAUGHT) == ([], 0.0)
    assert gold_coverage([["TEST 350"]], ["ml"], {}) == ([], 0.0)


def test_rows_report_gold_coverage_when_the_role_has_labels():
    rows = run_evaluation(
        profiles=[STUDENT], postings={"ML Engineer": "ml, cloud"}, baseline=lambda profile, text: [["TEST 400"]],
        extract=fake_extract, score=fake_score, courses=COURSES, requirements=DEGREE,
        gold=GOLD, course_skills=TAUGHT,
    )
    ours, theirs = rows
    # PathFinder's plan has TEST 301 (required, teaches algorithms) and TEST 350 (the ML elective).
    # No course teaches "cloud", so 2 of the 3 labeled skills are covered.
    assert ours["gold_skills"] == 3 and ours["gold_covered"] == 2
    assert ours["gold_coverage"] == round(2 / 3, 4)
    assert theirs["gold_skills"] == 3 and theirs["gold_covered"] == 0 and theirs["gold_coverage"] == 0.0
    assert summarize(rows)[PATHFINDER]["avg_gold_coverage_pct"] == 66.7
    assert "Avg gold coverage" in format_summary(rows)


def test_gold_columns_stay_empty_when_the_role_has_no_labels():
    rows = evaluate()   # the made-up "ML Engineer" role is not in data/posting_skills.json
    assert rows[0]["gold_skills"] == "" and rows[0]["gold_coverage"] == ""
    assert "avg_gold_coverage_pct" not in summarize(rows)[PATHFINDER]
    assert "Avg gold coverage" not in format_summary(rows)


def test_a_system_without_a_plan_covers_no_gold_skills():
    def crash(profile, text):
        raise ValueError("the model did not return a plan")
    rows = run_evaluation(
        profiles=[STUDENT], postings={"ML Engineer": "ml"}, baseline=crash, extract=fake_extract,
        score=fake_score, courses=COURSES, requirements=DEGREE, gold=GOLD, course_skills=TAUGHT,
    )
    assert rows[1]["system"] == LLM_ONLY and rows[1]["gold_skills"] == 3 and rows[1]["gold_coverage"] == 0.0


# --- skill extraction score -------------------------------------------------------

def test_extraction_score_counts_correct_missed_and_extra_skills():
    scores = extraction_scores(
        extract=fake_extract, postings={"Role A": "python, sql, excel"}, gold={"Role A": ["Python", "SQL", "Git", "AWS"]},
    )
    row = scores[0]
    assert (row["role"], row["gold"], row["extracted"], row["correct"]) == ("Role A", 4, 3, 2)
    assert row["precision"] == round(2 / 3, 4) and row["recall"] == 0.5
    assert row["f1"] == round(2 * (2 / 3) * 0.5 / (2 / 3 + 0.5), 4)
    assert row["missed"] == "AWS; Git" and row["extra"] == "excel"


def test_extraction_all_row_pools_the_counts_of_every_posting():
    scores = extraction_scores(
        extract=fake_extract,
        postings={"Role A": "python, sql, excel", "Role B": "java"},
        gold={"Role A": ["Python", "SQL", "Git", "AWS"], "Role B": ["Java"]},
    )
    assert [row["role"] for row in scores] == ["Role A", "Role B", ALL]
    total = scores[-1]
    assert (total["gold"], total["extracted"], total["correct"]) == (5, 4, 3)
    assert total["precision"] == 0.75 and total["recall"] == 0.6


def test_extraction_matches_roles_ignoring_case_and_skips_unlabeled_postings():
    scores = extraction_scores(
        extract=fake_extract, postings={"role a": "python", "Role C": "java"}, gold={"Role A": ["python"]},
    )
    assert [row["role"] for row in scores] == ["Role A", ALL] and scores[0]["recall"] == 1.0


def test_extractor_that_crashes_or_finds_nothing_scores_zero():
    def crash(text):
        raise ValueError("empty")
    for extract in (crash, lambda text: []):
        row = extraction_scores(extract=extract, postings={"Role A": "python"}, gold={"Role A": ["Python"]})[0]
        assert (row["extracted"], row["precision"], row["recall"], row["f1"]) == (0, 0.0, 0.0, 0.0)


def test_strict_scoring_raises_instead_of_scoring_a_failed_extractor_as_zero():
    def no_answer(text):
        raise RuntimeError("HF_TOKEN is not set.")
    with pytest.raises(RuntimeError):
        extraction_scores(extract=no_answer, postings={"Role A": "python"}, gold={"Role A": ["Python"]}, strict=True)


def test_llm_extractor_is_only_offered_when_an_llm_is_set_up(monkeypatch):
    assert llm_ready() == "" and llm_extractor() is None
    skills = pytest.importorskip("pathfinder.skills")
    if not hasattr(skills, "_skills_from_model"):
        pytest.skip("pathfinder/skills.py has no LLM extractor")
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    assert "Hugging Face" in llm_ready() and llm_extractor() is skills._skills_from_model
    monkeypatch.delenv("HF_TOKEN")
    monkeypatch.setenv("PATHFINDER_LLM_BASE_URL", "https://api.example.com/v1")
    monkeypatch.setenv("PATHFINDER_LLM_MODEL", "some-model")
    assert llm_ready() == "some-model at api.example.com" and llm_extractor() is skills._skills_from_model


def test_extraction_table_can_carry_its_own_title():
    scores = extraction_scores(extract=fake_extract, postings={"Role A": "python"}, gold={"Role A": ["Python"]})
    assert format_extraction(scores, title="LLM skill extraction").splitlines()[0] == "LLM skill extraction"


def test_nothing_to_score_gives_an_empty_list_and_a_clear_message():
    assert extraction_scores(extract=fake_extract, postings={}, gold={"Role A": ["Python"]}) == []
    assert "not scored yet" in format_extraction([])


def test_extraction_table_and_csv(tmp_path):
    scores = extraction_scores(extract=fake_extract, postings={"Role A": "python, excel"}, gold={"Role A": ["Python"]})
    text = format_extraction(scores)
    assert "Role A" in text and ALL in text and "50%" in text and "100%" in text
    path = write_csv(scores, tmp_path / "skill_extraction.csv", EXTRACTION_FIELDS)
    saved = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
    assert len(saved) == 2 and list(saved[0]) == EXTRACTION_FIELDS


def test_missing_label_files_load_as_empty(tmp_path):
    assert load_gold_skills(tmp_path / "nope.json") == {}
    assert load_course_skills(tmp_path / "nope.json") == {}


# --- the real dataset ----------------------------------------------------------

REAL_READY = bool(load_courses() and load_requirements() and load_profiles())
needs_data = pytest.mark.skipif(not REAL_READY, reason="data/ is not filled in yet")


def _ai_modules_ready():
    try:
        from pathfinder import matching, skills
    except Exception:
        return False
    return hasattr(skills, "extract_skills") and hasattr(matching, "score_courses")


@needs_data
def test_every_real_profile_gets_a_valid_pathfinder_plan():
    if not _ai_modules_ready():
        pytest.skip("extract_skills / score_courses are not written yet")
    rows = [row for row in run_evaluation(baseline=None) if row["system"] == PATHFINDER]
    assert len(rows) == len(load_profiles())
    assert all(row["valid"] for row in rows)


@needs_data
def test_command_line_script_writes_a_csv(tmp_path):
    if not _ai_modules_ready():
        pytest.skip("extract_skills / score_courses are not written yet")
    out = tmp_path / "results.csv"
    # conftest.py removes every LLM variable, so this never calls a real model and gives the same result everywhere.
    result = subprocess.run(
        [sys.executable, "eval/run_eval.py", "--out", str(out)], cwd=ROOT, capture_output=True, text=True,
        env=dict(os.environ),
    )
    assert result.returncode == 0, result.stderr
    assert "pathfinder" in result.stdout
    assert "No LLM is set up" in result.stdout
    assert "(100%)" not in result.stdout, "a baseline that could not run must not be scored as 100% invalid"
    assert len(list(csv.DictReader(open(out, newline="", encoding="utf-8")))) >= len(load_profiles())
    if load_postings() and load_gold_skills():
        assert "Skill extraction" in result.stdout
        saved = list(csv.DictReader(open(tmp_path / "skill_extraction.csv", newline="", encoding="utf-8")))
        assert saved[-1]["role"] == ALL


@needs_data
def test_real_postings_get_an_extraction_score_and_gold_coverage():
    if not _ai_modules_ready():
        pytest.skip("extract_skills / score_courses are not written yet")
    if not (load_postings() and load_gold_skills() and load_course_skills()):
        pytest.skip("job postings or hand labels are not in data/ yet")
    scores = extraction_scores()
    assert len(scores) == len(load_gold_skills()) + 1 and scores[-1]["role"] == ALL
    assert all(0.0 <= row["precision"] <= 1.0 and 0.0 <= row["recall"] <= 1.0 for row in scores)
    rows = run_evaluation(baseline=None)
    assert all(row["gold_skills"] != "" and 0.0 <= row["gold_coverage"] <= 1.0 for row in rows)


def test_progress_is_reported_once_per_profile():
    seen = []
    run_evaluation(
        profiles=[STUDENT, dict(STUDENT, id="S2")], postings={"ML Engineer": "ml"}, baseline=None,
        extract=fake_extract, score=fake_score, courses=COURSES, requirements=DEGREE,
        progress=lambda done, total: seen.append((done, total)),
    )
    assert seen == [(1, 2), (2, 2)]
