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


def test_app_opens_and_waits_for_input():
    app = open_app()
    assert app.title[0].value == "PathFinder"
    assert len(app.dataframe) == 0  # no plan until the button is clicked
    assert any("Build my plan" in note.value for note in app.info)


def test_building_a_plan_shows_a_valid_plan():
    app = open_app()
    app.button[0].click().run()
    assert not app.exception
    assert any("passes every check" in note.value for note in app.success)
    assert len(app.dataframe) >= 1
    labels = [metric.label for metric in app.metric]
    assert labels == ["Semesters", "Total units", "Rule violations", "Job skills covered"]
    assert app.metric[2].value == "0"


def test_example_student_fills_in_the_profile():
    app = open_app()
    position = next(i for i, p in enumerate(PROFILES) if p["completed"])
    app.selectbox[0].select_index(position + 1).run()
    assert not app.exception
    profile = PROFILES[position]
    assert set(app.multiselect[0].value) == set(profile["completed"])
    assert app.slider[0].value == profile["max_units"]
    assert app.slider[1].value == profile["semesters"]


def test_impossible_limits_show_a_clear_message():
    app = open_app()
    app.slider[1].set_value(1).run()
    app.button[0].click().run()
    assert not app.exception
    assert any("No valid plan" in note.value for note in app.error)
    assert len(app.dataframe) == 0


def test_posting_without_known_skills_still_gives_a_valid_plan():
    app = open_app()
    app.text_area[0].set_value("We want a friendly person who enjoys teamwork.").run()
    app.button[0].click().run()
    assert not app.exception
    assert any("No skills were recognized" in note.value for note in app.warning)
    assert any("passes every check" in note.value for note in app.success)
