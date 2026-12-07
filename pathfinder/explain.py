"""Create a short explanation for each course in a recommended plan."""
import json
import os
from pathlib import Path

from pathfinder.skills import call_hf_chat


DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "courses.json"


def load_courses():
    """Load the SFSU CS course dataset."""
    with open(DATA_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def _course_ids(plan):
    """Accept a flat list, a list of semesters, or a plan dictionary."""
    if isinstance(plan, dict):
        semesters = plan.get("semesters", [])
        result = []
        for semester in semesters:
            if isinstance(semester, dict):
                result.extend(semester.get("courses", []))
            elif isinstance(semester, list):
                result.extend(semester)
        return result

    if not isinstance(plan, list):
        raise ValueError("Plan must be a list or dictionary.")

    if plan and all(isinstance(item, list) for item in plan):
        return [course_id for semester in plan for course_id in semester]

    return plan


def _make_explanation(course, matched_skills, related_matches, role):
    """Write a template explanation, with an optional Hugging Face explanation."""
    if os.getenv("PATHFINDER_USE_HF_LLM", "0") == "1":
        prompt = (
            "Explain in two short sentences how this university course supports a student's career goal. "
            "Only use the supplied course information and skill matches. Do not invent course content.\n\n"
            f"Career goal: {role or 'not specified'}\n"
            f"Course: {course.get('id')} - {course.get('title')}\n"
            f"Course description: {course.get('description', '')}\n"
            f"Direct skill matches: {', '.join(matched_skills) or 'none'}\n"
            f"Related skill matches: {', '.join(related_matches) or 'none'}"
        )
        try:
            answer = call_hf_chat([
                {"role": "system", "content": "You write accurate academic course recommendation explanations."},
                {"role": "user", "content": prompt},
            ], max_tokens=140)
            if answer and answer.strip():
                return answer.strip()
        except Exception:
            pass

    parts = []
    if matched_skills:
        parts.append("Directly supports job skills: " + ", ".join(matched_skills) + ".")
    if related_matches:
        parts.append("May also support related skills: " + ", ".join(related_matches) + ".")
    if not parts:
        parts.append(
            "No direct job-skill match was identified; the course may still be needed "
            "for degree requirements or as a prerequisite for later courses."
        )
    if role:
        parts.append("Career goal: " + role + ".")
    return " ".join(parts)


def explain_plan(plan, profile=None, courses=None, skill_scores=None):
    """Explain why each course appears in a recommended plan.

    The function accepts the plan formats used by planner.py and app.py. The returned fields
    preserve the existing app's expected course_id, title, and explanation keys.
    """
    if courses is None:
        courses = load_courses()
    elif isinstance(courses, dict):
        courses = list(courses.values())

    if skill_scores is None:
        skill_scores = []

    course_lookup = {course["id"]: course for course in courses}
    score_lookup = {
        item["course_id"]: item
        for item in skill_scores
        if isinstance(item, dict) and item.get("course_id")
    }

    role = profile.get("target_role", "") if isinstance(profile, dict) else ""
    explanations = []

    for course_id in _course_ids(plan):
        course = course_lookup.get(course_id)
        if course is None:
            continue

        match = score_lookup.get(course_id, {})
        matched_skills = match.get("matched_skills", [])
        related_matches = match.get("related_matches", [])
        explanation = _make_explanation(course, matched_skills, related_matches, role)

        explanations.append({
            "course_id": course_id,
            "title": course.get("title", ""),
            "explanation": explanation,
            "matched_skills": matched_skills,
            "related_matches": related_matches,
        })

    return explanations
