"""Tests for skill extraction, course matching, and explanations."""
import json
from pathlib import Path

import pytest

from pathfinder.explain import explain_plan
from pathfinder.matching import score_courses
from pathfinder.skills import extract_skills

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def test_skill_extraction_meets_precision_target_on_labeled_postings():
    postings = json.loads((DATA / "job_postings.json").read_text())
    labels = json.loads((DATA / "posting_skills.json").read_text())
    expected = {item["role"]: set(item["skills"]) for item in labels}

    true_positive = 0
    false_positive = 0
    false_negative = 0

    for posting in postings:
        predicted = set(extract_skills(posting["text"]))
        actual = expected[posting["role"]]
        true_positive += len(predicted & actual)
        false_positive += len(predicted - actual)
        false_negative += len(actual - predicted)

    precision = true_positive / (true_positive + false_positive)
    recall = true_positive / (true_positive + false_negative)

    assert precision >= 0.80
    assert recall >= 0.80


def test_skill_extraction_does_not_confuse_c_with_cpp():
    assert extract_skills("Experience with C++ and C.")[:2] == ["C++", "C"]


def test_course_matching_uses_the_reviewed_course_skill_data():
    scores = score_courses(["machine learning"], use_embeddings=False)
    by_id = {item["course_id"]: item for item in scores}

    assert "machine learning" in by_id["CSC 665"]["matched_skills"]
    assert "machine learning" in by_id["CSC 671"]["matched_skills"]
    assert by_id["CSC 665"]["score"] > 0


def test_explanations_accept_a_semester_plan_and_include_skill_matches():
    scores = score_courses(["SQL"], use_embeddings=False)
    explanations = explain_plan([["CSC 675"]], skill_scores=scores)

    assert len(explanations) == 1
    assert explanations[0]["course_id"] == "CSC 675"
    assert "SQL" in explanations[0]["explanation"]


def test_empty_job_posting_is_rejected():
    with pytest.raises(ValueError):
        extract_skills("   ")


def test_llm_baseline_parses_a_model_plan(monkeypatch):
    from pathfinder import baseline

    def fake_chat(messages, max_tokens=400, temperature=0.1, model=None):
        return '```json\n[["CSC 101"], ["CSC 215"]]\n```'

    monkeypatch.setattr(baseline, "call_hf_chat", fake_chat)
    plan = baseline.baseline_plan(
        {"completed": [], "max_units": 15, "semesters": 8},
        "Entry-level software developer",
    )

    assert plan == [["CSC 101"], ["CSC 215"]]
