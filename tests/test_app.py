"""Tests for the Streamlit app (app.py), run headlessly with Streamlit's own test runner.

Run from the repo root with: python -m pytest -q
"""
import json
from pathlib import Path

import pytest

pytest.importorskip("ortools")
pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest  # noqa: E402

from pathfinder.validator import load_courses, load_requirements  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PROFILES_PATH = ROOT / "data" / "profiles.json"
PROFILES = json.loads(PROFILES_PATH.read_text()) if PROFILES_PATH.exists() and PROFILES_PATH.read_text().strip() else []


def _ai_modules_ready():
    try:
        from pathfinder import explain, matching, skills
    except Exception:
        return False
    return all(hasattr(m, f) for m, f in (
        (skills, "extract_skills"), (matching, "score_courses"), (explain, "explain_plan")))


pytestmark = pytest.mark.skipif(
    not (load_courses() and load_requirements() and PROFILES and _ai_modules_ready()),
    reason="the app needs the data files and the AI modules",
)


def open_app():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception
    return app


def planner(app):
    """The first tab, where a plan is built."""
    return app.tabs[0]


def text_of(block):
    """Everything a tab says in Markdown, as one string."""
    return "\n".join(item.value for item in block.markdown)


def test_app_opens_and_waits_for_input():
    app = open_app()
    assert app.title[0].value == "PathFinder"
    assert [tab.label for tab in app.tabs] == [
        "Build a plan", "How it works", "PathFinder vs. an LLM alone", "Results", "What we learned"]
    assert len(planner(app).dataframe) == 0  # no plan until the button is clicked
    assert any("Build my plan" in note.value for note in planner(app).info)


def test_building_a_plan_shows_a_valid_plan():
    app = open_app()
    planner(app).button[0].click().run()
    assert not app.exception
    assert any("passes every check" in note.value for note in planner(app).success)
    assert len(planner(app).dataframe) >= 1
    labels = [metric.label for metric in planner(app).metric]
    assert labels == ["Semesters", "Total units", "Rule violations", "Job skills covered"]
    assert planner(app).metric[2].value == "0"


def test_example_student_fills_in_the_profile():
    app = open_app()
    position = next(i for i, p in enumerate(PROFILES) if p["completed"])
    app.sidebar.selectbox[0].select_index(position + 1).run()
    assert not app.exception
    profile = PROFILES[position]
    assert set(app.sidebar.multiselect[0].value) == set(profile["completed"])
    assert app.sidebar.slider[0].value == profile["max_units"]
    assert app.sidebar.slider[1].value == profile["semesters"]


def test_impossible_limits_show_a_clear_message():
    app = open_app()
    app.sidebar.slider[1].set_value(1).run()
    planner(app).button[0].click().run()
    assert not app.exception
    assert any("No valid plan" in note.value for note in planner(app).error)
    assert len(planner(app).dataframe) == 0


def test_posting_without_known_skills_still_gives_a_valid_plan():
    app = open_app()
    planner(app).text_area[0].set_value("We want a friendly person who enjoys teamwork.").run()
    planner(app).button[0].click().run()
    assert not app.exception
    assert any("No skills were recognized" in note.value for note in planner(app).warning)
    assert any("passes every check" in note.value for note in planner(app).success)


def test_example_posting_picker_fills_the_posting_box():
    app = open_app()
    picker = planner(app).selectbox[0]
    assert picker.options[0] == "Short example (machine learning)"
    assert "Security Engineer" in picker.options
    picker.select("Security Engineer").run()
    assert not app.exception
    assert planner(app).text_area[0].value.startswith("Security Engineer")
    planner(app).button[0].click().run()
    assert not app.exception
    assert any("passes every check" in note.value for note in planner(app).success)
    assert planner(app).metric[2].value == "0"


def test_how_it_works_lists_the_five_steps_and_the_dataset():
    app = open_app()
    how = app.tabs[1]
    words = text_of(how)
    for step in ("1. Read the posting", "2. Score the courses", "3. Build the plan", "4. Check the plan", "5. Explain it"):
        assert step in words
    assert [metric.label for metric in how.metric] == ["Courses", "Required / elective", "Test students", "Job postings"]
    assert how.metric[0].value == str(len(load_courses()))
    assert how.metric[2].value == str(len(PROFILES))


# The three results tabs read the evaluation files saved in eval/. The checks below hold for any
# saved run in which the LLM-only baseline answered at least once; without one they are skipped.

def saved_run():
    from pathfinder import report
    rows = report.load_results()
    return rows if any(r["system"] == "llm_only" and report.ran(r) for r in rows) else None


needs_saved_run = pytest.mark.skipif(saved_run() is None, reason="eval/results.csv has no LLM-only plans")


@needs_saved_run
def test_comparison_shows_both_plans_and_the_rules_the_llm_broke():
    from pathfinder import report
    students = report.by_student(saved_run())
    people = {p["id"]: p for p in PROFILES}
    app = open_app()
    compare = app.tabs[2]
    options = compare.selectbox[0].options
    broken = next(o for o in options if "breaks" in o)
    compare.selectbox[0].select(broken).run()
    assert not app.exception
    compare = app.tabs[2]
    student = broken.split(" ")[0]
    expected = report.check_plan(students[student]["llm_only"]["plan"], people[student])
    assert [h.value for h in compare.subheader] == ["PathFinder", "An LLM alone"]
    assert [m.label for m in compare.metric] == ["Semesters", "Total units", "Rule violations"] * 2
    assert compare.metric[2].value == "0"                    # PathFinder's plan
    assert compare.metric[5].value == str(len(expected))     # the LLM's plan
    assert any("passes every check" in note.value for note in compare.success)
    assert any(f"breaks {len(expected)} rule" in note.value for note in compare.error)
    assert expected[0]["text"] in text_of(compare) or expected[0]["text"] in compare.error[0].value


@needs_saved_run
def test_comparison_says_so_when_the_llm_gave_no_answer():
    app = open_app()
    options = app.tabs[2].selectbox[0].options
    silent = [o for o in options if "gave no answer" in o]
    if not silent:
        pytest.skip("the model answered for every student in the saved run")
    app.tabs[2].selectbox[0].select(silent[0]).run()
    assert not app.exception
    assert any("returned no answer" in note.value for note in app.tabs[2].info)
    assert [m.label for m in app.tabs[2].metric] == ["Semesters", "Total units", "Rule violations"]


@needs_saved_run
def test_results_tab_reports_the_saved_run():
    from pathfinder import report
    from pathfinder.evaluation import LLM_ONLY, PATHFINDER
    summary = report.overview(saved_run())
    app = open_app()
    results = app.tabs[3]
    assert results.metric[0].label == "PathFinder plans that break a rule"
    assert results.metric[0].value == f"0 of {summary[PATHFINDER]['profiles']}"
    assert results.metric[1].value == f"{summary[LLM_ONLY]['invalid_plans']} of {summary[LLM_ONLY]['profiles']}"
    words = text_of(results)
    assert "| Plans that break a rule |" in words
    assert "Kind of mistake" in words and "Longer plans fail more" in words
    assert "Keyword list, first version" in words and "LLM extractor" in words


def test_results_tabs_explain_themselves_when_nothing_is_saved(tmp_path, monkeypatch):
    from pathfinder import report
    monkeypatch.setattr(report, "EVAL_DIR", tmp_path)   # an eval folder with no files in it
    app = open_app()
    assert any("no saved LLM-only plans" in note.value for note in app.tabs[2].info)
    assert any("no saved results" in note.value for note in app.tabs[3].info)
    assert len(app.tabs[2].selectbox) == 0


def test_what_we_learned_names_the_team():
    app = open_app()
    words = text_of(app.tabs[4])
    assert "Galo Reyes" in words and "Litton" in words and "Delger" in words
    assert "github.com/GaloReyes00/pathfinder" in words
