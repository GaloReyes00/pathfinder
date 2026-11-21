"""Evaluation for PathFinder: how valid and how career-relevant are the plans?

For every student profile it builds a plan with PathFinder and, once pathfinder/baseline.py has a
baseline_plan() function, with the LLM-only baseline too. Each plan gets two measurements:

  validity        validate_plan() violations. A plan with one or more violations is invalid.
                  A system that fails to return a usable plan at all also counts as invalid.
  skill coverage  share of the job posting's skills that at least one PLANNED course matches.
                  (Courses the student already completed are not counted.)

run_evaluation() returns one row per profile and system; format_summary() prints the comparison
table; write_csv() saves the rows. Run everything with:  python eval/run_eval.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from pathfinder.planner import NoValidPlan, _relevance_map, build_plan
from pathfinder.validator import load_courses, normalize_id, validate_plan

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PATHFINDER = "pathfinder"
LLM_ONLY = "llm_only"
FIELDS = [
    "profile_id", "target_role", "system", "produced_plan", "valid", "violations", "violation_types",
    "semesters", "units", "skills", "skills_covered", "skill_coverage", "covered_skills", "plan", "note",
]


def _read_json(path, default):
    path = Path(path)
    text = path.read_text().strip() if path.exists() else ""
    return json.loads(text) if text else default


def load_profiles(path=None):
    """Student profiles from data/profiles.json (empty list if the file is missing or empty)."""
    return _read_json(path or DATA_DIR / "profiles.json", [])


def load_postings(path=None):
    """Job postings from data/job_postings.json as {role in lower case: posting text}.

    File format: [{"role": "Data Engineer", "text": "We are hiring ..."}, ...]
    Returns {} while that file does not exist.
    """
    postings = _read_json(path or DATA_DIR / "job_postings.json", [])
    return {item["role"].strip().lower(): item["text"] for item in postings}


def posting_for(profile, postings):
    """The job posting text to use for a profile, matched on its target_role.

    Until a posting for that role is on file, the profile's role and interests stand in for it.
    """
    role = profile.get("target_role", "")
    text = postings.get(role.strip().lower())
    if text:
        return text
    return f"{role}. {profile.get('interests', '')}".strip(". ")


def skill_coverage(plan, skills, score, threshold=0.0):
    """Return (covered_skills, coverage between 0 and 1).

    A skill is covered when at least one planned course scores above `threshold` for that skill
    on its own, using the same score function the planner uses.
    """
    planned = {normalize_id(course) for semester in plan for course in semester}
    covered = []
    for skill in skills:
        scores = _relevance_map(score([skill]))
        if any(value > threshold for course_id, value in scores.items() if course_id in planned):
            covered.append(skill)
    return covered, (len(covered) / len(skills) if skills else 0.0)


def _well_formed(plan):
    return isinstance(plan, list) and all(
        isinstance(semester, list) and all(isinstance(course, str) for course in semester) for semester in plan
    )


def _row(profile, system, plan, skills, score, courses, requirements, failure=None, note=""):
    row = {
        "profile_id": profile.get("id", ""), "target_role": profile.get("target_role", ""), "system": system,
        "produced_plan": failure is None, "valid": False, "violations": 0, "violation_types": failure or "",
        "semesters": 0, "units": 0, "skills": len(skills), "skills_covered": 0, "skill_coverage": 0.0,
        "covered_skills": "", "plan": "", "note": note,
    }
    if failure is not None:
        return row
    problems = validate_plan(plan, profile, courses=courses, requirements=requirements)
    covered, coverage = skill_coverage(plan, skills, score)
    known = courses if courses is not None else load_courses()
    known = {normalize_id(k): v for k, v in known.items()} if isinstance(known, dict) else {
        normalize_id(c["id"]): c for c in known}
    row.update({
        "valid": not problems,
        "violations": len(problems),
        "violation_types": ";".join(sorted({p.split(":")[0] for p in problems})),
        "semesters": len(plan),
        "units": sum(known.get(normalize_id(c), {}).get("units", 0) for semester in plan for c in semester),
        "skills_covered": len(covered),
        "skill_coverage": round(coverage, 4),
        "covered_skills": "; ".join(covered),
        "plan": json.dumps(plan),
    })
    return row


def find_baseline():
    """Return pathfinder.baseline.baseline_plan if it has been written, otherwise None."""
    try:
        from pathfinder import baseline
    except Exception:
        return None
    return getattr(baseline, "baseline_plan", None)


def run_evaluation(profiles=None, postings=None, baseline="auto", extract=None, score=None,
                   courses=None, requirements=None):
    """Evaluate every profile. Returns a list of rows (dicts with the keys in FIELDS).

    profiles      list of profile dicts; defaults to data/profiles.json
    postings      {role: posting text}; defaults to data/job_postings.json
    baseline      "auto" uses pathfinder.baseline.baseline_plan when it exists, None skips the
                  baseline, or pass any function (profile, job_text) -> plan
    extract       function job_text -> list of skills; defaults to pathfinder.skills.extract_skills
    score         function skills -> course scores; defaults to pathfinder.matching.score_courses
    courses, requirements   passed through to the planner and validator (default: files in data/)
    """
    if extract is None:
        from pathfinder.skills import extract_skills as extract
    if score is None:
        from pathfinder.matching import score_courses as score
    profiles = load_profiles() if profiles is None else profiles
    postings = load_postings() if postings is None else {k.strip().lower(): v for k, v in postings.items()}
    baseline_fn = find_baseline() if baseline == "auto" else baseline

    cache = {}

    def cached_score(skills):
        key = tuple(skills)
        if key not in cache:
            cache[key] = score(list(skills))
        return cache[key]

    rows = []
    for profile in profiles:
        job_text = posting_for(profile, postings)
        try:
            skills = list(extract(job_text))
        except Exception:
            skills = []
        relevance = cached_score(skills) if skills else []

        try:
            plan = build_plan(profile, relevance, courses=courses, requirements=requirements)
            rows.append(_row(profile, PATHFINDER, plan, skills, cached_score, courses, requirements))
        except NoValidPlan as error:
            rows.append(_row(profile, PATHFINDER, None, skills, cached_score, courses, requirements,
                             failure="no_plan", note=str(error)))

        if baseline_fn is None:
            continue
        try:
            plan = baseline_fn(profile, job_text)
        except Exception as error:
            rows.append(_row(profile, LLM_ONLY, None, skills, cached_score, courses, requirements,
                             failure="error", note=f"{type(error).__name__}: {error}"))
            continue
        if not _well_formed(plan):
            rows.append(_row(profile, LLM_ONLY, None, skills, cached_score, courses, requirements,
                             failure="malformed_output", note="baseline did not return a list of semesters"))
            continue
        rows.append(_row(profile, LLM_ONLY, plan, skills, cached_score, courses, requirements))
    return rows


def summarize(rows):
    """Per system: number of profiles, invalid plans (count and %), average violations and coverage."""
    summary = {}
    for system in (PATHFINDER, LLM_ONLY):
        mine = [row for row in rows if row["system"] == system]
        if not mine:
            continue
        invalid = sum(1 for row in mine if not row["valid"])
        summary[system] = {
            "profiles": len(mine),
            "invalid_plans": invalid,
            "invalid_plans_pct": round(100 * invalid / len(mine), 1),
            "avg_violations": round(sum(row["violations"] for row in mine) / len(mine), 2),
            "avg_skill_coverage_pct": round(100 * sum(row["skill_coverage"] for row in mine) / len(mine), 1),
        }
    return summary


def format_summary(rows):
    """The comparison table as text, for the terminal, the notebook, and the report."""
    summary = summarize(rows)
    lines = [f"{'System':<12}{'Profiles':>9}{'Invalid plans':>16}{'Avg violations':>16}{'Avg skill coverage':>20}"]
    for system, stats in summary.items():
        invalid = f"{stats['invalid_plans']} ({stats['invalid_plans_pct']:g}%)"
        lines.append(
            f"{system:<12}{stats['profiles']:>9}{invalid:>16}{stats['avg_violations']:>16g}"
            f"{str(stats['avg_skill_coverage_pct']) + '%':>20}"
        )
    if not summary:
        lines.append("(no profiles to evaluate)")
    elif LLM_ONLY not in summary:
        lines.append("llm_only    not evaluated yet: pathfinder/baseline.py has no baseline_plan() function")
    return "\n".join(lines)


def write_csv(rows, path):
    """Save the evaluation rows as a CSV file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path
