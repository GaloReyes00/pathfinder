"""Evaluation for PathFinder: how valid and how career-relevant are the plans?

For every student profile it builds a plan with PathFinder and, once pathfinder/baseline.py has a
baseline_plan() function, with the LLM-only baseline too. Each plan gets three measurements:

  validity        validate_plan() violations. A plan with one or more violations is invalid.
                  A system that answers with something that is not a usable plan also counts as
                  invalid. A baseline call that never got an answer (no API token, a network error,
                  a rate limit) is recorded as "not_run" and left out of the comparison, because it
                  says nothing about how well the model plans.
  skill coverage  share of the job posting's skills that at least one PLANNED course matches.
                  (Courses the student already completed are not counted.) The skills come from
                  extract_skills() and the matches from score_courses(), the same code PathFinder
                  uses to choose electives.
  gold coverage   the same question answered from hand labels only: of the skills a person labeled
                  in the posting (data/posting_skills.json), the share that a planned course teaches
                  according to data/course_skills.json. It does not use skill extraction at all.
                  Caveat: score_courses() now reads data/course_skills.json too, so PathFinder
                  chooses electives using the same course labels this measure grades with. That
                  favors PathFinder over the baseline on this measure. Validity has no such bias.

run_evaluation() returns one row per profile and system; format_summary() prints the comparison
table; write_csv() saves the rows.

extraction_scores() is a separate measurement of skill extraction on its own: precision and recall
of extract_skills() against the hand labels for each posting.

Run everything with:  python eval/run_eval.py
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
NOT_RUN = "not_run"   # violation_types value for a baseline call that never got an answer
FIELDS = [
    "profile_id", "target_role", "system", "produced_plan", "valid", "violations", "violation_types",
    "semesters", "units", "skills", "skills_covered", "skill_coverage", "covered_skills",
    "gold_skills", "gold_covered", "gold_coverage", "plan", "note",
]
EXTRACTION_FIELDS = ["role", "gold", "extracted", "correct", "precision", "recall", "f1", "missed", "extra"]
ALL = "ALL"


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


def load_gold_skills(path=None):
    """Hand-labeled skills for each job posting, from data/posting_skills.json, as {role: [skills]}.

    File format: [{"role": "Data Engineer", "skills": ["SQL", "Python"]}, ...]
    Returns {} while that file does not exist.
    """
    labels = _read_json(path or DATA_DIR / "posting_skills.json", [])
    return {item["role"].strip(): list(item["skills"]) for item in labels}


def load_course_skills(path=None):
    """Hand-labeled skills each course teaches, from data/course_skills.json, as {course id: [skills]}.

    File format: [{"course_id": "CSC 620", "skills": ["natural language processing"]}, ...]
    Returns {} while that file does not exist.
    """
    labels = _read_json(path or DATA_DIR / "course_skills.json", [])
    return {normalize_id(item["course_id"]): list(item["skills"]) for item in labels}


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


def gold_coverage(plan, gold_skills, course_skills):
    """Return (covered_skills, coverage between 0 and 1), judged by hand labels only.

    gold_skills    the skills a person labeled in the job posting
    course_skills  {course id: [skills a person labeled that course as teaching]}
    A skill is covered when at least one planned course is labeled as teaching it. Skill names are
    compared ignoring case.
    """
    taught = {
        skill.lower()
        for semester in plan for course in semester
        for skill in course_skills.get(normalize_id(course), [])
    }
    covered = [skill for skill in gold_skills if skill.lower() in taught]
    return covered, (len(covered) / len(gold_skills) if gold_skills else 0.0)


def _well_formed(plan):
    return isinstance(plan, list) and all(
        isinstance(semester, list) and all(isinstance(course, str) for course in semester) for semester in plan
    )


def _row(profile, system, plan, skills, score, courses, requirements, failure=None, note="",
         gold=None, course_skills=None):
    """One result row. `gold` is the posting's hand-labeled skills, or None when it has no labels."""
    labeled = gold is not None
    row = {
        "profile_id": profile.get("id", ""), "target_role": profile.get("target_role", ""), "system": system,
        "produced_plan": failure is None, "valid": False, "violations": 0, "violation_types": failure or "",
        "semesters": 0, "units": 0, "skills": len(skills), "skills_covered": 0, "skill_coverage": 0.0,
        "covered_skills": "",
        "gold_skills": len(gold) if labeled else "", "gold_covered": 0 if labeled else "",
        "gold_coverage": 0.0 if labeled else "",
        "plan": "", "note": note,
    }
    if failure is not None:
        return row
    problems = validate_plan(plan, profile, courses=courses, requirements=requirements)
    covered, coverage = skill_coverage(plan, skills, score)
    if labeled:
        gold_hits, gold_share = gold_coverage(plan, gold, course_skills or {})
        row.update({"gold_covered": len(gold_hits), "gold_coverage": round(gold_share, 4)})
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
                   courses=None, requirements=None, gold=None, course_skills=None, progress=None):
    """Evaluate every profile. Returns a list of rows (dicts with the keys in FIELDS).

    profiles      list of profile dicts; defaults to data/profiles.json
    postings      {role: posting text}; defaults to data/job_postings.json
    baseline      "auto" uses pathfinder.baseline.baseline_plan when it exists, None skips the
                  baseline, or pass any function (profile, job_text) -> plan
    extract       function job_text -> list of skills; defaults to pathfinder.skills.extract_skills
    score         function skills -> course scores; defaults to pathfinder.matching.score_courses
    courses, requirements   passed through to the planner and validator (default: files in data/)
    gold          {role: [hand-labeled skills]}; defaults to data/posting_skills.json
    course_skills {course id: [hand-labeled skills]}; defaults to data/course_skills.json
    progress      optional function (done, total) called after each profile, for long LLM runs

    The gold_* columns stay empty for a profile whose target_role has no hand labels.
    """
    if extract is None:
        from pathfinder.skills import extract_skills as extract
    if score is None:
        from pathfinder.matching import score_courses as score
    profiles = load_profiles() if profiles is None else profiles
    postings = load_postings() if postings is None else {k.strip().lower(): v for k, v in postings.items()}
    baseline_fn = find_baseline() if baseline == "auto" else baseline
    gold = load_gold_skills() if gold is None else gold
    gold = {role.strip().lower(): labels for role, labels in gold.items()}
    taught = load_course_skills() if course_skills is None else {
        normalize_id(course_id): labels for course_id, labels in course_skills.items()}

    cache = {}

    def cached_score(skills):
        key = tuple(skills)
        if key not in cache:
            cache[key] = score(list(skills))
        return cache[key]

    rows = []
    for number, profile in enumerate(profiles, start=1):
        if progress and number > 1:
            progress(number - 1, len(profiles))
        job_text = posting_for(profile, postings)
        try:
            skills = list(extract(job_text))
        except Exception:
            skills = []
        relevance = cached_score(skills) if skills else []
        labels = gold.get(profile.get("target_role", "").strip().lower())

        def add(system, plan, failure=None, note=""):
            rows.append(_row(profile, system, plan, skills, cached_score, courses, requirements,
                             failure=failure, note=note, gold=labels, course_skills=taught))

        try:
            add(PATHFINDER, build_plan(profile, relevance, courses=courses, requirements=requirements))
        except NoValidPlan as error:
            add(PATHFINDER, None, failure="no_plan", note=str(error))

        if baseline_fn is None:
            continue
        try:
            plan = baseline_fn(profile, job_text)
        except ValueError as error:   # the model answered, but not with a usable plan: its failure
            add(LLM_ONLY, None, failure="malformed_output", note=f"{type(error).__name__}: {error}")
            continue
        except Exception as error:    # no answer at all (no token, network, rate limit): not a result
            add(LLM_ONLY, None, failure=NOT_RUN, note=f"{type(error).__name__}: {error}")
            continue
        if not _well_formed(plan):
            add(LLM_ONLY, None, failure="malformed_output", note="baseline did not return a list of semesters")
            continue
        add(LLM_ONLY, plan)
    if progress and profiles:
        progress(len(profiles), len(profiles))
    return rows


def summarize(rows):
    """Per system: number of profiles, invalid plans (count and %), average violations and coverage.

    "avg_gold_coverage_pct" is included only when at least one of the system's rows has hand labels,
    and it averages over those rows.

    Rows marked not_run (the system never answered) are left out of every number. "not_run" counts
    them when there are any. If the system did not run for any profile, its entry is only
    {"profiles": 0, "not_run": count, "reason": the first error}.
    """
    summary = {}
    for system in (PATHFINDER, LLM_ONLY):
        mine = [row for row in rows if row["system"] == system]
        if not mine:
            continue
        skipped = [row for row in mine if row["violation_types"] == NOT_RUN]
        mine = [row for row in mine if row["violation_types"] != NOT_RUN]
        if not mine:
            summary[system] = {"profiles": 0, "not_run": len(skipped), "reason": skipped[0]["note"]}
            continue
        invalid = sum(1 for row in mine if not row["valid"])
        summary[system] = {
            "profiles": len(mine),
            "invalid_plans": invalid,
            "invalid_plans_pct": round(100 * invalid / len(mine), 1),
            "avg_violations": round(sum(row["violations"] for row in mine) / len(mine), 2),
            "avg_skill_coverage_pct": round(100 * sum(row["skill_coverage"] for row in mine) / len(mine), 1),
        }
        labeled = [row["gold_coverage"] for row in mine if row.get("gold_coverage", "") != ""]
        if labeled:
            summary[system]["avg_gold_coverage_pct"] = round(100 * sum(labeled) / len(labeled), 1)
        if skipped:
            summary[system]["not_run"] = len(skipped)
    return summary


def format_summary(rows):
    """The comparison table as text, for the terminal, the notebook, and the report.

    The "Avg gold coverage" column appears only when the evaluated postings have hand labels.
    """
    summary = summarize(rows)
    with_gold = any("avg_gold_coverage_pct" in stats for stats in summary.values())
    header = f"{'System':<12}{'Profiles':>9}{'Invalid plans':>16}{'Avg violations':>16}{'Avg skill coverage':>20}"
    lines = [header + (f"{'Avg gold coverage':>19}" if with_gold else "")]
    notes = []
    for system, stats in summary.items():
        if not stats["profiles"]:
            notes.append(f"{system:<12}not evaluated: it did not run for any of the {stats['not_run']} profiles "
                         f"({stats['reason']})")
            continue
        if stats.get("not_run"):
            notes.append(f"{system:<12}{stats['not_run']} more profiles are left out because the system did not "
                         "run for them (see the note column in the CSV)")
        invalid = f"{stats['invalid_plans']} ({stats['invalid_plans_pct']:g}%)"
        line = (
            f"{system:<12}{stats['profiles']:>9}{invalid:>16}{stats['avg_violations']:>16g}"
            f"{str(stats['avg_skill_coverage_pct']) + '%':>20}"
        )
        if with_gold:
            gold_pct = stats.get("avg_gold_coverage_pct")
            line += f"{'-' if gold_pct is None else str(gold_pct) + '%':>19}"
        lines.append(line)
    lines.extend(notes)
    if not summary:
        lines.append("(no profiles to evaluate)")
    elif LLM_ONLY not in summary:
        lines.append("llm_only    not evaluated yet: pathfinder/baseline.py has no baseline_plan() function")
    return "\n".join(lines)


def llm_extractor():
    """The LLM skill extractor on its own, with no keyword fallback, or None when it cannot run here.

    extract_skills() quietly falls back to the keyword list when the model fails, so scoring it
    would mix the two. This returns pathfinder.skills._skills_from_model instead, and only when an
    LLM is set up (see llm_ready()).
    """
    try:
        from pathfinder import skills
    except Exception:
        return None
    extract = getattr(skills, "_skills_from_model", None)
    return extract if callable(extract) and llm_ready() else None


def llm_ready():
    """A short description of the LLM the baseline and LLM extraction will call, or "" when none is set up.

    Either PATHFINDER_LLM_BASE_URL (any OpenAI-compatible API, see pathfinder/llm.py) or HF_TOKEN.
    """
    import os
    try:
        from pathfinder import llm
        if llm.configured():
            return llm.describe()
    except Exception:
        pass
    if os.getenv("HF_TOKEN"):
        return os.getenv("HF_MODEL", "meta-llama/Llama-3.1-8B-Instruct") + " at Hugging Face"
    return ""


def extraction_scores(extract=None, postings=None, gold=None, strict=False):
    """Score skill extraction against the hand labels. One row per posting, then an ALL row.

    extract    function job_text -> list of skills; defaults to pathfinder.skills.extract_skills
    postings   {role: posting text}; defaults to data/job_postings.json
    gold       {role: [hand-labeled skills]}; defaults to data/posting_skills.json
    strict     False: an extractor that raises an error on a posting counts as having found nothing.
               True: the error is raised, so "the extractor did not run" is never scored as 0%.

    precision  of the skills that were extracted, the share that a person also labeled
    recall     of the skills a person labeled, the share that was extracted
    f1         the usual combination of the two: 2 * precision * recall / (precision + recall)

    Skill names are compared ignoring case. The ALL row adds up the counts of every posting before
    dividing (a micro average). A posting without hand labels is skipped. Returns [] when nothing
    can be scored.

    These scores only mean something for postings the extractor was not tuned on. If phrases from
    the labeled postings are added to the extractor's word list, recall on those postings goes up
    without the extractor getting any better on new postings.
    """
    if extract is None:
        from pathfinder.skills import extract_skills as extract
    postings = load_postings() if postings is None else postings
    postings = {role.strip().lower(): text for role, text in postings.items()}
    gold = load_gold_skills() if gold is None else gold

    def score_row(role, n_gold, n_found, n_correct, missed="", extra=""):
        precision = n_correct / n_found if n_found else 0.0
        recall = n_correct / n_gold if n_gold else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {
            "role": role, "gold": n_gold, "extracted": n_found, "correct": n_correct,
            "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4),
            "missed": missed, "extra": extra,
        }

    rows = []
    for role, labels in gold.items():
        text = postings.get(role.strip().lower())
        if not text:
            continue
        try:
            found = {skill.lower(): skill for skill in extract(text)}
        except Exception:
            if strict:
                raise
            found = {}
        wanted = {skill.lower(): skill for skill in labels}
        rows.append(score_row(
            role, len(wanted), len(found), len(wanted.keys() & found.keys()),
            missed="; ".join(sorted(wanted[key] for key in wanted.keys() - found.keys())),
            extra="; ".join(sorted(found[key] for key in found.keys() - wanted.keys())),
        ))
    if rows:
        rows.append(score_row(ALL, *(sum(row[key] for row in rows) for key in ("gold", "extracted", "correct"))))
    return rows


def format_extraction(scores, title="Skill extraction compared with the hand labels"):
    """The skill-extraction table as text, for the terminal, the notebook, and the report."""
    if not scores:
        return "Skill extraction: not scored yet (needs data/job_postings.json and data/posting_skills.json)"
    width = max(len(row["role"]) for row in scores) + 2
    lines = [
        title,
        f"{'Posting':<{width}}{'Labeled':>8}{'Extracted':>11}{'Correct':>9}{'Precision':>11}{'Recall':>8}{'F1':>7}",
    ]
    for row in scores:
        lines.append(
            f"{row['role']:<{width}}{row['gold']:>8}{row['extracted']:>11}{row['correct']:>9}"
            f"{row['precision']:>11.0%}{row['recall']:>8.0%}{row['f1']:>7.2f}"
        )
    return "\n".join(lines)


def write_csv(rows, path, fields=None):
    """Save rows as a CSV file. `fields` defaults to the evaluation columns in FIELDS."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path
