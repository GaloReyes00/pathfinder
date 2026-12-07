"""LLM-only baseline for comparison with PathFinder's constraint-based planner.

The model receives the student profile, job posting, complete course catalog, and degree
requirements. It returns a semester plan directly; this module does not call the OR-Tools
planner or repair the model's answer. The evaluation module checks the returned plan afterward.
"""
import json
import re

from pathfinder.skills import call_hf_chat
from pathfinder.validator import load_courses, load_requirements


def baseline_plan(profile, job_text, courses=None, requirements=None, model=None):
    """Ask a Hugging Face chat model to create a semester plan without using the solver.

    Requires HF_TOKEN. Set HF_MODEL to choose a model other than the default.
    Returns a list of semesters, where each semester is a list of course IDs.
    """
    if courses is None:
        courses = load_courses()
    if requirements is None:
        requirements = load_requirements() or {}

    if isinstance(courses, dict):
        course_list = list(courses.values())
    else:
        course_list = courses

    catalog = []
    for course in course_list:
        catalog.append({
            "id": course.get("id"),
            "title": course.get("title"),
            "units": course.get("units"),
            "description": course.get("description", ""),
            "prereqs": course.get("prereqs", {}),
            "coreqs": course.get("coreqs", []),
        })

    request = {
        "student_profile": profile,
        "job_posting": job_text,
        "courses": catalog,
        "degree_requirements": requirements,
    }

    prompt = (
        "Create a semester-by-semester university course plan for this student. "
        "You are the LLM-only baseline: choose and order courses yourself. Do not use a solver. "
        "Use only course IDs in the supplied catalog. Never schedule a completed course or repeat a course. "
        "Prerequisites must be completed in an earlier semester. Corequisites may be taken in the same "
        "semester or an earlier semester. Do not exceed the student's unit limit or semester limit. "
        "Include all required degree courses and enough approved electives to meet elective_units. "
        "Prefer courses relevant to the job posting. Return ONLY valid JSON in this exact format: "
        '[["CSC 101", "MATH 226"], ["CSC 215"]]. Do not include markdown or explanations.\n\n'
        + json.dumps(request, ensure_ascii=False)
    )

    answer = call_hf_chat([
        {"role": "system", "content": "You are a university course planning assistant. Return only the requested JSON."},
        {"role": "user", "content": prompt},
    ], max_tokens=1800, temperature=0.1, model=model)

    # Accept a JSON array even if the model wraps it in a code block or short explanation.
    match = re.search(r"\[\s*\[[\s\S]*?\]\s*\]", answer)
    if not match:
        raise ValueError("The baseline model did not return a JSON list of semesters.")

    try:
        plan = json.loads(match.group(0))
    except json.JSONDecodeError as error:
        raise ValueError("The baseline model returned invalid JSON.") from error

    if not isinstance(plan, list) or any(
        not isinstance(semester, list) or any(not isinstance(course_id, str) for course_id in semester)
        for semester in plan
    ):
        raise ValueError("The baseline model must return a list of lists of course IDs.")

    return plan