"""PathFinder web app.

Run it from the repo root with:
    streamlit run app.py

The student fills in a profile and pastes a job posting. The app then
  1. extracts the skills the posting asks for          (pathfinder/skills.py)
  2. scores every course against those skills          (pathfinder/matching.py)
  3. builds a valid semester-by-semester plan          (pathfinder/planner.py)
  4. checks the plan against every rule                (pathfinder/validator.py)
  5. explains the electives it chose                   (pathfinder/explain.py)
"""
import json
from pathlib import Path

import streamlit as st

from pathfinder.evaluation import skill_coverage
from pathfinder.explain import explain_plan
from pathfinder.matching import score_courses
from pathfinder.planner import NoValidPlan, build_plan
from pathfinder.skills import extract_skills
from pathfinder.validator import load_courses, load_requirements, normalize_id, validate_plan

ROOT = Path(__file__).resolve().parent
FROM_SCRATCH = "Start from scratch"
EXAMPLE_POSTING = (
    "We are hiring a Machine Learning Engineer.\n\n"
    "Requirements:\n"
    "- Python\n"
    "- Machine learning and deep learning\n"
    "- Neural networks\n"
    "- Algorithms and data structures\n"
    "- SQL and databases\n"
)


def load_profiles():
    path = ROOT / "data" / "profiles.json"
    text = path.read_text().strip() if path.exists() else ""
    return json.loads(text) if text else []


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

required_ids = {normalize_id(c) for c in requirements.get("required", [])}
elective_ids = {normalize_id(c) for c in requirements.get("electives", [])}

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

posting = st.text_area(
    "Job posting", value=EXAMPLE_POSTING, height=200,
    help="Paste the text of a job posting for the career you want.",
)

if st.button("Build my plan", type="primary"):
    profile = {"completed": completed, "max_units": max_units, "semesters": semesters}
    st.session_state["result"] = build_result(profile, posting, courses, requirements)

result = st.session_state.get("result")
if result is None:
    st.info("Fill in your profile on the left, paste a job posting, and click Build my plan.")
    st.stop()

st.subheader("Skills found in the posting")
if result["skills"]:
    st.write(", ".join(result["skills"]))
else:
    st.warning("No skills were recognized in this posting, so electives are chosen without job relevance.")

if "error" in result:
    st.error(result["error"])
    st.stop()

plan, problems = result["plan"], result["problems"]
matches = matched_skills_by_course(result["scores"])
total_units = sum(courses[normalize_id(c)].get("units", 0) for semester in plan for c in semester)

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
    units = sum(courses[normalize_id(c)].get("units", 0) for c in semester)
    st.markdown(f"**Semester {number}** ({units} units)")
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

st.caption(
    "Class prototype for CSC 603. It covers computer science major courses only, not general education, "
    "and it is not official academic advising."
)
