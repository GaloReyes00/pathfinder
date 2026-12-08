"""PathFinder web app.

Run it from the repo root with:
    streamlit run app.py

The first tab is the planner. The student fills in a profile and pastes a job posting, and the app
  1. extracts the skills the posting asks for          (pathfinder/skills.py)
  2. scores every course against those skills          (pathfinder/matching.py)
  3. builds a valid semester-by-semester plan          (pathfinder/planner.py)
  4. checks the plan against every rule                (pathfinder/validator.py)
  5. explains the courses it chose                     (pathfinder/explain.py)

The other tabs present the project: how it works, PathFinder next to an LLM planning alone, the
evaluation results, and what we learned. They read the saved evaluation files in eval/ through
pathfinder/report.py and never call a model.
"""
import json
from pathlib import Path

import streamlit as st

from pathfinder import report
from pathfinder.evaluation import (
    LLM_ONLY, PATHFINDER, load_gold_skills, load_postings, posting_for, skill_coverage,
)
from pathfinder.explain import explain_plan
from pathfinder.matching import score_courses
from pathfinder.planner import NoValidPlan, build_plan
from pathfinder.skills import SKILL_ALIASES, extract_skills
from pathfinder.validator import load_courses, load_requirements, normalize_id, validate_plan

ROOT = Path(__file__).resolve().parent
FROM_SCRATCH = "Start from scratch"
SHORT_EXAMPLE = "Short example (machine learning)"
EXAMPLE_POSTING = (
    "We are hiring a Machine Learning Engineer.\n\n"
    "Requirements:\n"
    "- Python\n"
    "- Machine learning and deep learning\n"
    "- Neural networks\n"
    "- Algorithms and data structures\n"
    "- SQL and databases\n"
)
STEPS = [
    ("Read the posting", "Find the skills the job asks for.",
     f"A keyword list of {len(SKILL_ALIASES)} skills by default. An LLM extractor is optional."),
    ("Score the courses", "Match every course to those skills.",
     "Hand labels of what each course teaches, plus sentence embeddings."),
    ("Build the plan", "Pick the courses and put them in semesters.",
     "A constraint solver (Google OR-Tools CP-SAT). No AI."),
    ("Check the plan", "List every rule the plan breaks.",
     "A separate validator. It also grades the LLM's plans."),
    ("Explain it", "Say which job skills each course covers.",
     "Templates by default. LLM-written explanations are optional."),
]
TEAM = [
    ("Galo Reyes", "Planner, validator, evaluation, app", "GaloReyes00"),
    ("Litton", "Courses, degree requirements, student profiles, job postings, hand labels", "lclc16"),
    ("Delger", "Skill extraction, course matching, explanations, LLM-only baseline", "924468698"),
]


def load_profiles():
    path = ROOT / "data" / "profiles.json"
    text = path.read_text().strip() if path.exists() else ""
    return json.loads(text) if text else []


def load_example_postings():
    """{name shown in the picker: posting text}: the short example first, then data/job_postings.json."""
    examples = {SHORT_EXAMPLE: EXAMPLE_POSTING}
    path = ROOT / "data" / "job_postings.json"
    text = path.read_text().strip() if path.exists() else ""
    for item in json.loads(text) if text else []:
        examples[item["role"]] = item["text"]
    return examples


def matched_skills_by_course(scores):
    """{course id: [skills it matches]} from score_courses() output, when that detail is available."""
    if not isinstance(scores, list):
        return {}
    result = {}
    for item in scores:
        if not isinstance(item, dict) or not item.get("course_id"):
            continue
        direct = list(item.get("matched_skills") or [])
        related = [skill + " (related)" for skill in item.get("related_matches") or []]
        result[normalize_id(item["course_id"])] = direct + related
    return result


def build_result(profile, posting, courses, requirements):
    """Run the whole pipeline once and return everything the page shows."""
    skills = list(extract_skills(posting)) if posting.strip() else []
    scores = score_courses(skills) if skills else []
    try:
        plan = build_plan(profile, scores, courses=courses, requirements=requirements)
    except NoValidPlan as error:
        return {"error": str(error), "skills": skills, "profile": profile}
    problems = validate_plan(plan, profile, courses=courses, requirements=requirements)
    covered, _ = skill_coverage(plan, skills, score_courses)
    return {
        "plan": plan,
        "problems": problems,
        "skills": skills,
        "scores": scores,
        "covered": covered,
        "profile": profile,
    }


def percent(share):
    """0.652 -> '65%'. Whole percents, for the extraction scores."""
    return f"{round(100 * share)}%"


def units_in(semester, courses):
    return sum(courses.get(normalize_id(c), {}).get("units", 0) for c in semester)


def run_description(run_info):
    """'gpt-oss-120b through Groq' style name of the model in the saved run, or a general phrase."""
    described = (run_info.get("llm") or "").strip()
    return described.replace(" at ", ", called through ") if described else "a large language model"


# --------------------------------------------------------------------------- tab 1: the planner

def show_planner(profile, courses, requirements):
    required_ids = {normalize_id(c) for c in requirements.get("required", [])}
    elective_ids = {normalize_id(c) for c in requirements.get("electives", [])}

    examples = load_example_postings()
    picked = st.selectbox(
        "Example job posting", list(examples),
        help="Pick one of our example postings to fill the box below, or paste your own over it.",
    )
    posting = st.text_area(
        "Job posting", value=examples[picked], height=200, key=f"posting-{picked}",
        help="Paste the text of a job posting for the career you want.",
    )

    if st.button("Build my plan", type="primary"):
        st.session_state["result"] = build_result(profile, posting, courses, requirements)

    result = st.session_state.get("result")
    if result is None:
        st.info("Fill in your profile on the left, paste a job posting, and click Build my plan.")
        return

    st.subheader("Skills found in the posting")
    if result["skills"]:
        st.write(", ".join(result["skills"]))
    else:
        st.warning("No skills were recognized in this posting, so electives are chosen without job relevance.")

    if "error" in result:
        st.error(result["error"])
        return

    plan, problems = result["plan"], result["problems"]
    matches = matched_skills_by_course(result["scores"])
    total_units = sum(units_in(semester, courses) for semester in plan)

    first, second, third, fourth = st.columns(4)
    first.metric("Semesters", len(plan))
    second.metric("Total units", total_units)
    third.metric("Rule violations", len(problems))
    fourth.metric("Job skills covered", f"{len(result['covered'])} of {len(result['skills'])}")

    if problems:
        st.error("This plan breaks a rule:")
        for problem in problems:
            st.write(f"- {problem}")
    else:
        st.success(
            "This plan passes every check: prerequisites, corequisites, unit limits, and degree requirements."
        )

    st.subheader("Your plan")
    if not plan:
        st.write("Nothing left to schedule: your completed courses already meet the requirements.")
    for number, semester in enumerate(plan, start=1):
        st.markdown(f"**Semester {number}** ({units_in(semester, courses)} units)")
        rows = []
        for course_id in semester:
            key = normalize_id(course_id)
            if key in required_ids:
                counts_as = "Required"
            elif key in elective_ids:
                counts_as = "Elective"
            else:
                counts_as = "Prerequisite only"
            rows.append({
                "Course": course_id,
                "Title": courses[key].get("title", ""),
                "Units": courses[key].get("units", 0),
                "Counts as": counts_as,
                "Job skills it covers": ", ".join(matches.get(key, [])),
            })
        st.dataframe(rows, hide_index=True)

    planned_courses = [course_id for semester in plan for course_id in semester]
    if planned_courses:
        st.subheader("Why these courses")
        try:
            explanations = explain_plan(
                planned_courses,
                profile=result.get("profile"),
                skill_scores=result["scores"],
            )
            for item in explanations:
                st.write(f"- **{item['course_id']} - {item['title']}:** {item['explanation']}")
        except Exception:  # the plan itself remains available if explanations fail
            st.info("Explanations are not available right now.")


# --------------------------------------------------------------------------- tab 2: how it works

def show_how_it_works(courses, requirements, profiles):
    known = set(courses)
    required = [c for c in requirements.get("required", []) if normalize_id(c) in known]
    electives = [c for c in requirements.get("electives", []) if normalize_id(c) in known]
    postings, labels = load_postings(), load_gold_skills()

    st.subheader("The problem")
    st.write(
        "A computer science student at SFSU picks 15 units of electives, and nothing connects that "
        "choice to the job they want. A chatbot can suggest courses that sound right, but a degree plan "
        "also has to follow every prerequisite, unit limit and degree requirement. PathFinder takes the "
        "courses a student has finished and a job posting, and returns a semester-by-semester plan to "
        "graduation that favors the electives that job asks for."
    )

    st.subheader("Five steps from a job posting to a checked plan")
    for column, (number, (title, what, how)) in zip(st.columns(len(STEPS)), enumerate(STEPS, start=1)):
        with column.container(border=True):
            st.markdown(f"**{number}. {title}**")
            st.write(what)
            st.caption(how)
    st.write(
        "The idea: use language understanding where the input is messy text (steps 1, 2 and 5), and a "
        "solver where the answer has to be exactly right (steps 3 and 4)."
    )

    left, right = st.columns(2)
    with left:
        st.subheader("Rules the planner cannot break")
        st.markdown(
            "- A prerequisite is finished in an earlier semester\n"
            "- A corequisite is taken in the same semester or earlier\n"
            "- No semester goes over the student's unit limit\n"
            "- Every required course is in the plan\n"
            f"- The plan reaches {requirements.get('elective_units', 0)} elective units"
        )
    with right:
        st.subheader("Among the valid plans, it picks")
        st.markdown(
            "1. The electives most relevant to the job posting\n"
            "2. Then the fewest semesters\n"
            "3. Then the lower course number, so the same student and posting get the same plan on "
            "every computer"
        )

    st.subheader("What it runs on")
    first, second, third, fourth = st.columns(4)
    first.metric("Courses", len(courses), help="From the SFSU Bulletin 2025-2026.")
    second.metric("Required / elective", f"{len(required)} / {len(electives)}")
    third.metric("Test students", len(profiles), help="Synthetic profiles. No real student records are used.")
    fourth.metric("Job postings", len(postings), help="Synthetic postings, one for each target role.")
    st.caption(
        f"To grade the system without using its own code, we hand-labeled {sum(len(v) for v in labels.values())} "
        "skills in the job postings and the skills each course teaches."
    )


# --------------------------------------------------------------------------- tab 3: PathFinder vs. an LLM

def plan_table(semester, courses, problems):
    """One semester as a Markdown table. `problems` are report.check_plan() items for this semester."""
    lines = ["| Course | Title | Units | Rule check |", "|---|---|---|---|"]
    for course_id in semester:
        key = normalize_id(course_id)
        broken = "; ".join(item["text"] for item in problems if item["course"] == key)
        check = f":red[**{broken}**]" if broken else "OK"
        info = courses.get(key, {})
        lines.append(f"| {course_id} | {info.get('title', 'not in the catalog')} | {info.get('units', '')} | {check} |")
    return "\n".join(lines)


def show_one_plan(column, heading, row, profile, courses, requirements):
    """The summary at the top of one side of the comparison. Returns that plan's broken rules."""
    with column:
        st.subheader(heading)
        if row is None or not report.ran(row) or row["plan"] is None:
            st.info("The model returned no answer for this student, so this student is left out of the comparison.")
            return None
        plan = row["plan"]
        problems = report.check_plan(plan, profile, courses=courses, requirements=requirements)
        first, second, third = st.columns(3)
        first.metric("Semesters", report.semesters_used(plan))
        second.metric("Total units", sum(units_in(semester, courses) for semester in plan))
        third.metric("Rule violations", len(problems))
        if problems:
            st.error("\n".join(
                [f"**This plan breaks {len(problems)} rule{'s' if len(problems) != 1 else ''}:**"]
                + [f"- {_sentence(item)}" for item in problems]
            ))
        else:
            st.success("**This plan passes every check.**")
        return problems


def _sentence(item):
    """One broken rule as a line of text: 'Semester 5: CSC 415 needs CSC 340 in an earlier semester'."""
    if item["course"]:
        return f"Semester {item['semester']}: {item['course']} {item['text']}"
    if item["semester"]:
        return f"Semester {item['semester']} {item['text']}"
    return item["text"]


def show_comparison(courses, requirements, profiles):
    rows = report.load_results()
    students = report.by_student(rows)
    compared = [p for p in profiles if LLM_ONLY in students.get(p["id"], {}) and PATHFINDER in students[p["id"]]]
    if not compared or not any(report.ran(students[p["id"]][LLM_ONLY]) for p in compared):
        st.info(
            "There are no saved LLM-only plans to compare yet. Run `python eval/run_eval.py` with a "
            "model set up (see the README) to create them."
        )
        return

    run_info = report.load_run_info()
    st.write(
        "What happens if a language model writes the whole plan by itself? We gave the same student, "
        f"job posting, course catalog and degree rules to {run_description(run_info)}, and asked for "
        "a full plan. Below are its real answers from our evaluation run"
        + (f" on {run_info['date']}" if run_info.get("date") else "")
        + ", next to PathFinder's plan for the same student. The rule check on both sides runs now, "
        "with the same validator."
    )

    def label(profile):
        llm_row = students[profile["id"]][LLM_ONLY]
        if not report.ran(llm_row):
            verdict = "the LLM gave no answer"
        elif llm_row["valid"]:
            verdict = "LLM plan is valid"
        else:
            verdict = f"LLM plan breaks {llm_row['violations']} rule{'s' if llm_row['violations'] != 1 else ''}"
        done = len(profile.get("completed", []))
        return f"{profile['id']} · {profile.get('target_role', '')} · {done} courses finished · {verdict}"

    labels = [label(profile) for profile in compared]
    profile = compared[labels.index(st.selectbox("Student", labels, key="compare-student"))]
    st.caption(
        f"{profile.get('description', '')} Limit: {profile.get('max_units')} units per semester, "
        f"{profile.get('semesters')} semesters."
    )
    with st.expander("The job posting this student is aiming for"):
        st.text(posting_for(profile, load_postings()))

    left, right = st.columns(2)
    ours = show_one_plan(left, "PathFinder", students[profile["id"]][PATHFINDER], profile, courses, requirements)
    theirs = show_one_plan(right, "An LLM alone", students[profile["id"]][LLM_ONLY], profile, courses, requirements)

    our_plan = students[profile["id"]][PATHFINDER]["plan"] or []
    their_plan = (students[profile["id"]][LLM_ONLY]["plan"] or []) if theirs is not None else []
    for number in range(1, max(len(our_plan), len(their_plan)) + 1):
        left, right = st.columns(2)
        for column, plan, problems in ((left, our_plan, ours or []), (right, their_plan, theirs or [])):
            if number > len(plan) or not plan[number - 1]:
                continue
            semester = plan[number - 1]
            here = [item for item in problems if item["semester"] == number]
            over = "; ".join(item["text"] for item in here if item["course"] is None)
            with column:
                st.markdown(
                    f"**Semester {number}** ({units_in(semester, courses)} units)"
                    + (f" :red[**{over}**]" if over else "")
                )
                st.markdown(plan_table(semester, courses, here))


# --------------------------------------------------------------------------- tab 4: results

def show_results(courses, requirements, profiles):
    rows = report.load_results()
    summary = report.overview(rows)
    ours, theirs = summary.get(PATHFINDER), summary.get(LLM_ONLY)
    if not ours:
        st.info("There are no saved results yet. Run `python eval/run_eval.py` to create eval/results.csv.")
        return
    llm_ran = bool(theirs and theirs.get("profiles"))
    run_info = report.load_run_info()

    st.write(
        f"We built a plan for each of {ours['profiles']} test students, each against the job posting for "
        "the role that student wants."
        + (f" The LLM-only baseline is {run_description(run_info)}." if llm_ran else "")
        + (f" Run date: {run_info['date']}." if run_info.get("date") else "")
    )

    first, second, third = st.columns(3)
    first.metric("PathFinder plans that break a rule", f"{ours['invalid_plans']} of {ours['profiles']}")
    if llm_ran:
        second.metric(
            "LLM-only plans that break a rule",
            f"{theirs['invalid_plans']} of {theirs['profiles']}",
            help=f"{theirs['invalid_plans_pct']}% of the plans the model returned.",
        )
        third.metric(
            "Job skills covered (PathFinder / LLM)",
            f"{ours['avg_skill_coverage_pct']}% / {theirs['avg_skill_coverage_pct']}%",
        )
    else:
        third.metric("Job skills covered", f"{ours['avg_skill_coverage_pct']}%")

    def cell(entry, key, suffix=""):
        return f"{entry[key]}{suffix}" if entry and key in entry else "not run"

    lines = [
        "| | PathFinder | An LLM alone |", "|---|---|---|",
        f"| Students evaluated | {cell(ours, 'profiles')} | {cell(theirs if llm_ran else None, 'profiles')} |",
        f"| Plans that break a rule | {ours['invalid_plans']} ({ours['invalid_plans_pct']}%) | "
        + (f"{theirs['invalid_plans']} ({theirs['invalid_plans_pct']}%)" if llm_ran else "not run") + " |",
        f"| Rule violations per plan | {cell(ours, 'avg_violations')} | {cell(theirs if llm_ran else None, 'avg_violations')} |",
        f"| Job skills covered by the plan | {cell(ours, 'avg_skill_coverage_pct', '%')} | "
        f"{cell(theirs if llm_ran else None, 'avg_skill_coverage_pct', '%')} |",
        f"| Hand-labeled job skills covered | {cell(ours, 'avg_gold_coverage_pct', '%')} | "
        f"{cell(theirs if llm_ran else None, 'avg_gold_coverage_pct', '%')} |",
        f"| Semesters to graduate | {cell(ours, 'avg_semesters')} | {cell(theirs if llm_ran else None, 'avg_semesters')} |",
    ]
    st.markdown("\n".join(lines))
    if llm_ran and theirs.get("not_run"):
        st.caption(
            f"{theirs['not_run']} student is left out of the LLM column because the model returned no answer. "
            "A call with no answer is not counted as a failed plan."
            if theirs["not_run"] == 1 else
            f"{theirs['not_run']} students are left out of the LLM column because the model returned no answer. "
            "A call with no answer is not counted as a failed plan."
        )

    if llm_ran:
        st.subheader("What the LLM alone got wrong")
        counts, invalid_plans = report.mistakes(rows, profiles, courses=courses, requirements=requirements)
        total = sum(counts.values())
        if total:
            left, right = st.columns(2)
            with left:
                st.markdown(f"**{total} broken rules in {invalid_plans} plans**")
                st.markdown("\n".join(
                    ["| Kind of mistake | Times |", "|---|---|"]
                    + [f"| {name} | {count} |" for name, count in counts.most_common()]
                ))
                same = counts.get(report.SAME_SEMESTER, 0)
                if same:
                    st.write(
                        f"{same} of the {total} put a course in the same semester as its prerequisite. The "
                        "prompt says in words that a prerequisite must be finished in an earlier semester."
                    )
            with right:
                st.markdown("**Longer plans fail more**")
                progress = report.by_progress(rows, profiles)
                st.markdown("\n".join(
                    ["| Courses the student had finished | LLM plans that break a rule |", "|---|---|"]
                    + [f"| {group['label']} | {group['invalid']} of {group['students']} |" for group in progress]
                ))
                st.write(
                    "The fewer courses a student has finished, the more semesters the model has to "
                    "order correctly, and the more often it gets one wrong."
                )

    table = report.extraction_table()
    st.subheader("Skill extraction (step 1)")
    st.markdown("\n".join(
        ["| Extractor | Skills it named that were right (precision) | Labeled skills it found (recall) |", "|---|---|---|"]
        + [f"| {item['extractor']} | {percent(item['precision'])} | {percent(item['recall'])} |" for item in table]
    ))
    st.caption(
        "Compared with the skills a person labeled in the six job postings. The extended keyword list was "
        "tuned on these same postings, so its score is not a fair test. New postings would be."
    )

    st.subheader("How to read these numbers")
    st.markdown(
        "- This is one run of one model. LLM answers change from run to run, and another model may do "
        "better or worse.\n"
        "- The students and job postings are synthetic. The courses and rules are from the SFSU Bulletin.\n"
        "- Coverage cannot reach 100%: some skills in the postings, such as AWS, are not taught by any "
        "course in our dataset.\n"
        "- The hand-labeled coverage favors PathFinder a little, because its course matching reads the "
        "same course labels that measure uses."
    )


# --------------------------------------------------------------------------- tab 5: what we learned

def show_lessons():
    left, middle, right = st.columns(3)
    with left.container(border=True):
        st.markdown("**An LLM alone cannot be trusted with the rules**")
        st.write(
            "It chose relevant courses about as well as PathFinder, but most of its plans broke a "
            "prerequisite. Rules that must hold belong in a solver, not in a prompt."
        )
    with middle.container(border=True):
        st.markdown("**Skill extraction is the weak step**")
        st.write(
            "Our first keyword list missed skills a posting described in other words. The LLM extractor "
            "named no wrong skills but found fewer of them. We still need a fair test on new postings."
        )
    with right.container(border=True):
        st.markdown("**Ties made results unrepeatable**")
        st.write(
            "Equally relevant electives were picked differently on different computers, so our numbers "
            "moved. A tie-break rule fixed it, and tests now shuffle the solver to prove it."
        )

    left, right = st.columns(2)
    with left:
        st.subheader("Limits")
        st.markdown(
            "- It plans the computer science major courses in our dataset, not general education\n"
            "- It does not know class times or which semester a course is offered\n"
            "- It is a class project, not official advising. Check any plan with an SFSU advisor"
        )
    with right:
        st.subheader("Next steps")
        st.markdown(
            "- Test skill extraction on job postings we did not tune on\n"
            "- Send the validator's errors back to the LLM and count how many plans it can repair\n"
            "- A usability study with SFSU students\n"
            "- More electives and semester offerings"
        )

    st.subheader("Team")
    st.markdown("\n".join(
        ["| Person | Built | GitHub |", "|---|---|---|"]
        + [f"| {name} | {built} | [{handle}](https://github.com/{handle}) |" for name, built, handle in TEAM]
    ))
    st.write("Code, data and results: [github.com/GaloReyes00/pathfinder](https://github.com/GaloReyes00/pathfinder)")


# --------------------------------------------------------------------------- the page

st.set_page_config(page_title="PathFinder", layout="wide")
st.title("PathFinder")
st.caption(
    "A career-driven course planner for SFSU Computer Science. Paste a job posting and get a "
    "semester-by-semester plan that follows every prerequisite and degree rule."
)

courses = load_courses()
requirements = load_requirements() or {}
profiles = load_profiles()
if not courses:
    st.error("data/courses.json is empty, so there are no courses to plan with.")
    st.stop()

with st.sidebar:
    st.header("Your profile")
    labels = [FROM_SCRATCH] + [f"{p['id']}: {p['description']}" for p in profiles]
    choice = st.selectbox("Example student", labels, help="Pick an example to fill in the profile, or start from scratch.")
    example = profiles[labels.index(choice) - 1] if choice != FROM_SCRATCH else {}
    known = {normalize_id(c) for c in example.get("completed", [])}
    completed = st.multiselect(
        "Courses you have completed",
        options=[course["id"] for course in courses.values()],
        default=[course["id"] for course_id, course in courses.items() if course_id in known],
        format_func=lambda course_id: f"{course_id} - {courses[normalize_id(course_id)].get('title', '')}",
        key=f"completed-{choice}",
    )
    max_units = st.slider("Most units per semester", 3, 19, int(example.get("max_units", 15)), key=f"units-{choice}")
    semesters = st.slider("Semesters you have left", 1, 12, int(example.get("semesters", 8)), key=f"semesters-{choice}")
    st.caption("The profile is used by the Build a plan tab.")

planner_tab, how_tab, compare_tab, results_tab, lessons_tab = st.tabs(
    ["Build a plan", "How it works", "PathFinder vs. an LLM alone", "Results", "What we learned"]
)
with planner_tab:
    show_planner({"completed": completed, "max_units": max_units, "semesters": semesters}, courses, requirements)
with how_tab:
    show_how_it_works(courses, requirements, profiles)
with compare_tab:
    show_comparison(courses, requirements, profiles)
with results_tab:
    show_results(courses, requirements, profiles)
with lessons_tab:
    show_lessons()

st.caption(
    "Class prototype for CSC 603. It covers computer science major courses only, not general education, "
    "and it is not official academic advising."
)
