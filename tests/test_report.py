"""Tests for pathfinder/report.py, which turns the saved evaluation files into the app's tables.

Run from the repo root with: python -m pytest -q
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from pathfinder import report
from pathfinder.evaluation import FIELDS, LLM_ONLY, NOT_RUN, PATHFINDER, write_csv

ROOT = Path(__file__).resolve().parent.parent

# A tiny catalog: B needs A first, and D is the only elective.
COURSES = [
    {"id": "CSC 1", "title": "A", "units": 3, "prereqs": None, "coreqs": None},
    {"id": "CSC 2", "title": "B", "units": 3, "prereqs": "CSC 1", "coreqs": None},
    {"id": "CSC 3", "title": "C", "units": 3, "prereqs": {"any": ["CSC 1", "CSC 9"]}, "coreqs": None},
    {"id": "CSC 4", "title": "D", "units": 3, "prereqs": None, "coreqs": None},
]
REQUIREMENTS = {"required": ["CSC 1", "CSC 2"], "electives": ["CSC 4"], "elective_units": 3}
STUDENT = {"id": "S1", "completed": [], "max_units": 6, "semesters": 4}


def row(profile_id, system, plan=None, valid=True, violations=0, failure="", semesters=None, coverage=0.5):
    """One results row as load_results() returns it, with the fields these tests look at filled in."""
    base = dict.fromkeys(FIELDS, "")
    base.update({
        "profile_id": profile_id, "system": system, "produced_plan": plan is not None, "valid": valid,
        "violations": violations, "violation_types": failure,
        "semesters": len(plan or []) if semesters is None else semesters, "units": 0, "skills": 2,
        "skills_covered": 1, "skill_coverage": coverage, "plan": plan,
    })
    return base


def as_saved(result):
    """The same row the way run_evaluation() writes it: the plan as JSON text."""
    return dict(result, plan=json.dumps(result["plan"]) if result["plan"] is not None else "")


def labels(plan, student=STUDENT):
    return [item["label"] for item in report.check_plan(plan, student, courses=COURSES, requirements=REQUIREMENTS)]


def test_results_file_round_trips_with_its_types(tmp_path):
    saved = [
        as_saved(row("S1", PATHFINDER, plan=[["CSC 1"], ["CSC 2", "CSC 4"]])),
        as_saved(row("S1", LLM_ONLY, failure=NOT_RUN)),
    ]
    path = write_csv(saved, tmp_path / "results.csv")
    loaded = report.load_results(path)
    assert loaded[0]["plan"] == [["CSC 1"], ["CSC 2", "CSC 4"]]
    assert loaded[0]["valid"] is True and loaded[0]["violations"] == 0
    assert loaded[0]["skill_coverage"] == 0.5 and loaded[0]["gold_coverage"] == ""
    assert loaded[1]["plan"] is None and loaded[1]["produced_plan"] is False
    assert report.ran(loaded[0]) and not report.ran(loaded[1])


def test_missing_files_load_as_nothing(tmp_path):
    assert report.load_results(tmp_path / "none.csv") == []
    assert report.load_run_info(tmp_path) == {}
    (tmp_path / "run_info.json").write_text("not json")
    assert report.load_run_info(tmp_path) == {}
    assert [item["extractor"] for item in report.extraction_table(tmp_path)] == ["Keyword list, first version"]


def test_run_info_is_read_back(tmp_path):
    (tmp_path / "run_info.json").write_text('{"date": "December 7, 2026", "llm": "some-model at example.com"}')
    assert report.load_run_info(tmp_path) == {"date": "December 7, 2026", "llm": "some-model at example.com"}


def test_rows_are_grouped_by_student_in_file_order():
    rows = [row("S2", PATHFINDER), row("S2", LLM_ONLY), row("S1", PATHFINDER)]
    students = report.by_student(rows)
    assert list(students) == ["S2", "S1"]
    assert set(students["S2"]) == {PATHFINDER, LLM_ONLY} and set(students["S1"]) == {PATHFINDER}


def test_overview_adds_average_semesters_and_skips_rows_that_did_not_run():
    rows = [
        row("S1", PATHFINDER, plan=[["CSC 1"], ["CSC 2"]]),
        row("S2", PATHFINDER, plan=[["CSC 1"], ["CSC 2"], ["CSC 4"], ["CSC 3"]]),
        row("S1", LLM_ONLY, plan=[["CSC 1"], ["CSC 2"], []], valid=False, violations=2),   # padded with an empty one
        row("S2", LLM_ONLY, failure=NOT_RUN),
    ]
    summary = report.overview(rows)
    assert summary[PATHFINDER]["avg_semesters"] == 3.0 and summary[PATHFINDER]["invalid_plans"] == 0
    assert summary[LLM_ONLY]["profiles"] == 1 and summary[LLM_ONLY]["not_run"] == 1
    assert summary[LLM_ONLY]["avg_semesters"] == 2.0 and summary[LLM_ONLY]["invalid_plans"] == 1


def test_empty_semesters_do_not_count_as_semesters_used():
    assert report.semesters_used([["CSC 1"], [], ["CSC 2"], []]) == 2
    assert report.semesters_used([]) == 0 and report.semesters_used(None) == 0


@pytest.mark.parametrize("message, kind, semester, course, text", [
    ("prereq: Semester 4: CSC 256 needs CSC 230 in an earlier semester.", "prereq", 4, "CSC 256",
     "needs CSC 230 in an earlier semester"),
    ("coreq: Semester 2: PHYS 222 needs PHYS 220 in the same semester or earlier.", "coreq", 2, "PHYS 222",
     "needs PHYS 220 in the same semester or earlier"),
    ("already_completed: Semester 1: MATH 225 was already completed.", "already_completed", 1, "MATH 225",
     "was already completed"),
    ("repeat: Semester 3: CSC 101 is already scheduled in semester 1.", "repeat", 3, "CSC 101",
     "is already scheduled in semester 1"),
    ("unknown_course: Semester 2: XYZ 1 is not in the course dataset.", "unknown_course", 2, "XYZ 1",
     "is not in the course dataset"),
    ("units: Semester 3 has 18 units but the limit is 15.", "units", 3, None, "has 18 units but the limit is 15"),
    ("semesters: Plan uses 9 semesters but the limit is 8.", "semesters", None, None,
     "Plan uses 9 semesters but the limit is 8"),
    ("requirement: Required course CSC 648 is never scheduled.", "requirement", None, None,
     "Required course CSC 648 is never scheduled"),
])
def test_validator_messages_are_split_into_parts(message, kind, semester, course, text):
    assert report.problem_parts(message) == {"kind": kind, "semester": semester, "course": course, "text": text}


def test_a_valid_plan_has_nothing_to_report():
    assert labels([["CSC 1"], ["CSC 2", "CSC 4"]]) == []


def test_prerequisite_in_the_same_semester_is_told_apart_from_one_that_comes_later():
    assert labels([["CSC 1", "CSC 2"], ["CSC 4"]]) == [report.SAME_SEMESTER]
    assert labels([["CSC 2"], ["CSC 1", "CSC 4"]]) == [report.BEFORE_PREREQ]


def test_prerequisite_that_is_never_taken():
    found = report.check_plan([["CSC 2", "CSC 4"]], STUDENT, courses=COURSES, requirements=REQUIREMENTS)
    assert [item["label"] for item in found] == [report.PREREQ_NEVER, report.REQUIRED_MISSING]
    assert found[0]["course"] == "CSC 2" and found[0]["semester"] == 1


def test_either_or_prerequisite_counts_as_same_semester_when_one_option_sits_beside_it():
    assert labels([["CSC 1", "CSC 3"], ["CSC 2", "CSC 4"]]) == [report.SAME_SEMESTER]


def test_other_kinds_of_mistakes_get_plain_names():
    over = labels([["CSC 1", "CSC 4"], ["CSC 2"]], dict(STUDENT, max_units=3))
    assert over == ["Over the unit limit"]
    assert labels([["CSC 1"], ["CSC 2"]]) == [report.TOO_FEW_ELECTIVES]
    done = labels([["CSC 1"], ["CSC 2", "CSC 4"]], dict(STUDENT, completed=["CSC 1"]))
    assert done == ["Course the student already finished"]
    assert labels([["CSC 1"], ["CSC 2", "CSC 4"], ["CSC 4"]]) == ["Course scheduled twice"]
    assert labels([["CSC 1", "XYZ 9"], ["CSC 2", "CSC 4"]]) == ["Course that is not in the catalog"]


def test_mistakes_are_counted_over_one_systems_plans_only():
    rows = [
        row("S1", PATHFINDER, plan=[["CSC 1"], ["CSC 2", "CSC 4"]]),
        row("S1", LLM_ONLY, plan=[["CSC 1", "CSC 2"], ["CSC 4"]], valid=False, violations=1),
        row("S2", LLM_ONLY, plan=[["CSC 2"], ["CSC 1"]], valid=False, violations=2),
        row("S3", LLM_ONLY, failure=NOT_RUN),
    ]
    people = [STUDENT, dict(STUDENT, id="S2"), dict(STUDENT, id="S3")]
    counts, invalid = report.mistakes(rows, people, courses=COURSES, requirements=REQUIREMENTS)
    assert invalid == 2
    assert counts == {report.SAME_SEMESTER: 1, report.BEFORE_PREREQ: 1, report.TOO_FEW_ELECTIVES: 1}
    counts, invalid = report.mistakes(rows, people, system=PATHFINDER, courses=COURSES, requirements=REQUIREMENTS)
    assert invalid == 0 and not counts


def test_plans_are_grouped_by_how_far_along_the_student_is():
    people = [
        {"id": "S1", "completed": []},
        {"id": "S2", "completed": ["CSC 1"]},
        {"id": "S3", "completed": ["CSC 1", "CSC 2", "CSC 4"]},
        {"id": "S4", "completed": []},
    ]
    rows = [
        row("S1", LLM_ONLY, plan=[[]], valid=False, violations=1),
        row("S2", LLM_ONLY, plan=[[]], valid=True),
        row("S3", LLM_ONLY, plan=[[]], valid=False, violations=1),
        row("S4", LLM_ONLY, failure=NOT_RUN),
        row("S1", PATHFINDER, plan=[[]]),
    ]
    table = report.by_progress(rows, people, groups=((0, 0), (1, 2), (3, None), (50, None)))
    assert table == [
        {"label": "None (starting from scratch)", "students": 1, "invalid": 1},
        {"label": "1 to 2", "students": 1, "invalid": 0},
        {"label": "3 or more", "students": 1, "invalid": 1},
    ]


def test_extraction_table_reads_the_pooled_row_of_each_file(tmp_path):
    header = "role,gold,extracted,correct,precision,recall,f1,missed,extra\n"
    (tmp_path / "skill_extraction.csv").write_text(header + "A,2,2,2,1.0,1.0,1.0,,\nALL,4,5,4,0.8,1.0,0.89,,\n")
    (tmp_path / "skill_extraction_llm.csv").write_text(header + "ALL,4,2,2,1.0,0.5,0.67,,\n")
    table = report.extraction_table(tmp_path)
    assert [item["extractor"].split(",")[0] for item in table] == ["Keyword list", "Keyword list", "LLM extractor"]
    assert table[0]["precision"] == pytest.approx(45 / 46) and table[0]["recall"] == pytest.approx(45 / 65)
    assert (table[1]["precision"], table[1]["recall"]) == (0.8, 1.0)
    assert (table[2]["precision"], table[2]["recall"]) == (1.0, 0.5)


def test_saved_results_in_the_repo_load_and_pathfinder_breaks_no_rule():
    rows = report.load_results()
    if not rows:
        pytest.skip("eval/results.csv has not been created yet")
    from pathfinder.evaluation import load_profiles
    ours = [r for r in rows if r["system"] == PATHFINDER]
    assert ours and all(r["valid"] and r["violations"] == 0 for r in ours)
    counts, invalid = report.mistakes(rows, load_profiles(), system=PATHFINDER)
    assert invalid == 0 and not counts
    # the saved LLM rows agree with what the validator finds in their plans today
    counts, invalid = report.mistakes(rows, load_profiles())
    theirs = [r for r in rows if r["system"] == LLM_ONLY and report.ran(r)]
    assert invalid == sum(not r["valid"] for r in theirs)
    assert sum(counts.values()) == sum(r["violations"] for r in theirs)


def test_command_line_run_records_its_date_and_model(tmp_path):
    out = tmp_path / "results.csv"
    result = subprocess.run(
        [sys.executable, "eval/run_eval.py", "--out", str(out)], cwd=ROOT, capture_output=True, text=True,
        env={**__import__("os").environ, "PATHFINDER_LLM_BASE_URL": "", "PATHFINDER_LLM_API_KEY": "",
             "PATHFINDER_LLM_MODEL": "", "HF_TOKEN": "", "PATHFINDER_USE_EMBEDDINGS": "0"},
    )
    assert result.returncode == 0, result.stderr
    info = report.load_run_info(tmp_path)
    assert info["llm"] is None and info["date"].endswith(str(__import__("datetime").date.today().year))


NO_LLM = {"PATHFINDER_LLM_BASE_URL": "", "PATHFINDER_LLM_API_KEY": "", "PATHFINDER_LLM_MODEL": "", "HF_TOKEN": "",
          "PATHFINDER_USE_EMBEDDINGS": "0"}


def run_eval(*arguments):
    return subprocess.run(
        [sys.executable, "eval/run_eval.py", *arguments], cwd=ROOT, capture_output=True, text=True,
        env={**__import__("os").environ, **NO_LLM},
    )


def test_a_run_without_an_llm_does_not_wipe_saved_llm_plans(tmp_path):
    out = tmp_path / "results.csv"
    saved = [as_saved(row("P01", PATHFINDER, plan=[["CSC 101"]])),
             as_saved(row("P01", LLM_ONLY, plan=[["CSC 101"]], valid=False, violations=1))]
    write_csv(saved, out)
    before = out.read_text()

    result = run_eval("--out", str(out))
    assert result.returncode == 0, result.stderr
    assert "is left as it is" in result.stdout
    assert out.read_text() == before and not (tmp_path / "run_info.json").exists()

    result = run_eval("--out", str(out), "--overwrite")
    assert result.returncode == 0, result.stderr
    assert out.read_text() != before and (tmp_path / "run_info.json").exists()


def test_a_run_without_an_llm_replaces_a_file_that_has_no_llm_plans(tmp_path):
    out = tmp_path / "results.csv"
    write_csv([as_saved(row("P01", PATHFINDER, plan=[["CSC 101"]])), as_saved(row("P01", LLM_ONLY, failure=NOT_RUN))], out)
    before = out.read_text()
    result = run_eval("--out", str(out))
    assert result.returncode == 0, result.stderr
    assert "is left as it is" not in result.stdout and out.read_text() != before
