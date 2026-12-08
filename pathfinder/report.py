"""Tables for the app's results pages, read from the saved evaluation files in eval/.

Nothing here calls a model. It reads eval/results.csv, eval/skill_extraction.csv,
eval/skill_extraction_llm.csv and eval/run_info.json (all written by eval/run_eval.py), and it
re-checks the saved plans with the validator so the app can show exactly which rules a plan breaks.
"""
import csv
import json
import re
from collections import Counter
from pathlib import Path

from pathfinder.evaluation import ALL, LLM_ONLY, NOT_RUN, summarize
from pathfinder.validator import load_courses, normalize_id, unmet_prereqs, validate_plan

EVAL_DIR = Path(__file__).resolve().parent.parent / "eval"

# The keyword list as it was first scored on December 6, 2026, before phrases from the six postings
# were added to it (eval/skill_extraction.csv in commit 2653403: 45 correct of 46 extracted, 65 labeled).
FIRST_KEYWORD_LIST = {"precision": 45 / 46, "recall": 45 / 65}

_BOOLS = ("produced_plan", "valid")
_INTS = ("violations", "semesters", "units", "skills", "skills_covered", "gold_skills", "gold_covered")
_FLOATS = ("skill_coverage", "gold_coverage")

# What each kind of broken rule is called on the results page.
SAME_SEMESTER = "Course in the same semester as its prerequisite"
BEFORE_PREREQ = "Course before its prerequisite"
PREREQ_NEVER = "Prerequisite never taken"
LABELS = {
    "coreq": "Corequisite missing",
    "units": "Over the unit limit",
    "already_completed": "Course the student already finished",
    "repeat": "Course scheduled twice",
    "unknown_course": "Course that is not in the catalog",
    "semesters": "Too many semesters",
}
TOO_FEW_ELECTIVES = "Too few elective units"
REQUIRED_MISSING = "Required course missing"


def load_results(path=None):
    """The rows of eval/results.csv with the types run_evaluation() gives them. [] if there is no file.

    "plan" comes back as a list of semesters, or None when the system produced no plan.
    """
    path = Path(path) if path else EVAL_DIR / "results.csv"
    if not path.exists():
        return []
    rows = []
    with open(path, newline="") as handle:
        for raw in csv.DictReader(handle):
            row = dict(raw)
            for field in _BOOLS:
                row[field] = raw.get(field) == "True"
            for field in _INTS:
                row[field] = int(raw[field]) if raw.get(field, "") != "" else ""
            for field in _FLOATS:
                row[field] = float(raw[field]) if raw.get(field, "") != "" else ""
            row["plan"] = json.loads(raw["plan"]) if raw.get("plan") else None
            rows.append(row)
    return rows


def load_run_info(eval_dir=None):
    """What eval/run_info.json says about the saved run ({"date": ..., "llm": ...}), or {}."""
    path = Path(eval_dir or EVAL_DIR) / "run_info.json"
    try:
        info = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return info if isinstance(info, dict) else {}


def ran(row):
    """False for a row that only records that the system never answered."""
    return row["violation_types"] != NOT_RUN


def by_student(rows):
    """{profile id: {system: row}}, in the order the students appear in the file."""
    students = {}
    for row in rows:
        students.setdefault(row["profile_id"], {})[row["system"]] = row
    return students


def semesters_used(plan):
    """How many semesters of a plan have at least one course. A model sometimes pads its answer
    with an empty semester, which should not count as time the student spends."""
    return sum(1 for semester in plan or [] if semester)


def overview(rows):
    """summarize() for each system, plus "avg_semesters": the average number of semesters that have
    courses in them, over the plans that were evaluated."""
    summary = summarize(rows)
    for system, entry in summary.items():
        mine = [row for row in rows if row["system"] == system and ran(row) and row["plan"] is not None]
        if mine:
            entry["avg_semesters"] = round(sum(semesters_used(row["plan"]) for row in mine) / len(mine), 2)
    return summary


def problem_parts(problem):
    """Split one validator message into its parts.

    Returns {"kind", "semester", "course", "text"}. "semester" and "course" are None when the
    message is about the whole plan; "course" is None when it is about a whole semester.
    "text" is the message without the kind and without the "Semester N: COURSE" lead-in.
    """
    kind, _, rest = problem.partition(": ")
    about_course = re.match(r"Semester (\d+): (.+?) (needs .*|was already .*|is already .*|is not .*)$", rest)
    if about_course:
        return {"kind": kind, "semester": int(about_course.group(1)),
                "course": normalize_id(about_course.group(2)), "text": about_course.group(3).rstrip(".")}
    about_semester = re.match(r"Semester (\d+) (.*)$", rest)
    if about_semester:
        return {"kind": kind, "semester": int(about_semester.group(1)), "course": None,
                "text": about_semester.group(2).rstrip(".")}
    return {"kind": kind, "semester": None, "course": None, "text": rest.rstrip(".")}


def check_plan(plan, profile, courses=None, requirements=None):
    """Validate a saved plan now and describe every broken rule.

    Returns a list of problem_parts() dicts, each with one more key, "label": the plain name of the
    kind of mistake. Prerequisite mistakes are split three ways: the prerequisite sits in the same
    semester as the course, it comes later in the plan, or it is never taken at all.
    """
    known = courses if courses is not None else load_courses()
    known = ({normalize_id(key): value for key, value in known.items()} if isinstance(known, dict)
             else {normalize_id(course["id"]): course for course in known})
    semesters = [[normalize_id(c) for c in semester if normalize_id(c) in known] for semester in plan]
    completed = {normalize_id(c) for c in profile.get("completed", [])}
    everything = completed.union(*semesters) if semesters else set(completed)

    found = []
    for problem in validate_plan(plan, profile, courses=courses, requirements=requirements):
        parts = problem_parts(problem)
        if parts["kind"] == "prereq" and parts["course"] in known and parts["semester"]:
            number = parts["semester"]
            earlier = completed.union(*semesters[:number - 1]) if number > 1 else set(completed)
            rule = known[parts["course"]].get("prereqs")
            if not unmet_prereqs(rule, earlier | set(semesters[number - 1])):
                parts["label"] = SAME_SEMESTER
            elif not unmet_prereqs(rule, everything):
                parts["label"] = BEFORE_PREREQ
            else:
                parts["label"] = PREREQ_NEVER
        elif parts["kind"] == "requirement":
            parts["label"] = TOO_FEW_ELECTIVES if "elective units" in parts["text"] else REQUIRED_MISSING
        else:
            parts["label"] = LABELS.get(parts["kind"], parts["kind"])
        found.append(parts)
    return found


def mistakes(rows, profiles, system=LLM_ONLY, courses=None, requirements=None):
    """Count every broken rule in one system's saved plans, by kind of mistake.

    Returns (Counter {label: count}, number of plans with at least one broken rule).
    """
    people = {profile["id"]: profile for profile in profiles}
    counts, invalid_plans = Counter(), 0
    for row in rows:
        if row["system"] != system or not ran(row) or row["plan"] is None or row["profile_id"] not in people:
            continue
        found = check_plan(row["plan"], people[row["profile_id"]], courses=courses, requirements=requirements)
        counts.update(item["label"] for item in found)
        invalid_plans += bool(found)
    return counts, invalid_plans


def by_progress(rows, profiles, system=LLM_ONLY, groups=((0, 0), (1, 8), (9, 15), (16, None))):
    """How often one system's plans break a rule, grouped by how many courses the student had finished.

    Returns [{"label", "students", "invalid"}], one entry per group that has students.
    """
    people = {profile["id"]: profile for profile in profiles}
    table = []
    for low, high in groups:
        if high is None:
            label = f"{low} or more"
        elif low == high:
            label = "None (starting from scratch)" if low == 0 else str(low)
        else:
            label = f"{low} to {high}"
        mine = [
            row for row in rows
            if row["system"] == system and ran(row) and row["profile_id"] in people
            and low <= len(people[row["profile_id"]].get("completed", []))
            and (high is None or len(people[row["profile_id"]].get("completed", [])) <= high)
        ]
        if mine:
            table.append({"label": label, "students": len(mine), "invalid": sum(not row["valid"] for row in mine)})
    return table


def _all_row(path):
    """The pooled ALL row of a skill-extraction CSV as {"precision", "recall"}, or None."""
    path = Path(path)
    if not path.exists():
        return None
    with open(path, newline="") as handle:
        for raw in csv.DictReader(handle):
            if raw.get("role") == ALL:
                return {"precision": float(raw["precision"]), "recall": float(raw["recall"])}
    return None


def extraction_table(eval_dir=None):
    """Precision and recall of each skill extractor we scored, as [{"extractor", "precision", "recall"}]."""
    eval_dir = Path(eval_dir or EVAL_DIR)
    table = [{"extractor": "Keyword list, first version", **FIRST_KEYWORD_LIST}]
    keyword = _all_row(eval_dir / "skill_extraction.csv")
    if keyword:
        table.append({"extractor": "Keyword list, extended with phrases from these same postings", **keyword})
    llm = _all_row(eval_dir / "skill_extraction_llm.csv")
    if llm:
        table.append({"extractor": "LLM extractor", **llm})
    return table
