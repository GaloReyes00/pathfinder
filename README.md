# PathFinder

**An AI-powered, career-driven curriculum advisor for SFSU Computer Science.**
CSC 603 (Generative AI) capstone, San Francisco State University, Fall 2026.

A student picks the courses they have finished and pastes a job posting. PathFinder returns a
semester-by-semester plan to graduation that favors the electives most relevant to that job, and
every plan is checked against the degree rules before it is shown.

## How it works

| Step | Function | What it does |
|---|---|---|
| 1 | `extract_skills(job_text)` | Finds the technical skills a job posting asks for |
| 2 | `score_courses(skills)` | Scores every course by how well it matches those skills |
| 3 | `build_plan(profile, scores)` | Builds the plan with a constraint solver (OR-Tools CP-SAT) |
| 4 | `validate_plan(plan, profile)` | Independently checks the plan and lists every broken rule |
| 5 | `explain_plan(...)` | Says why each elective was chosen |

The planner treats the degree rules as hard constraints: prerequisites in an earlier semester,
corequisites in the same semester or earlier, the student's unit limit per semester, every required
course, and enough elective units. Among the plans that satisfy all of them, it picks the one with
the most job-relevant electives, then the fewest semesters. Remaining ties go to the lower course
number, so the same student and job posting get the same plan on every machine.

A plan is a list of semesters, for example `[["CSC 101", "MATH 226"], ["CSC 215"]]`.
A profile looks like `{"completed": ["CSC 101"], "max_units": 15, "semesters": 8}`.

## Run it

**Live app:** <https://pathfinder-sfsu.streamlit.app>. Pick an example student, paste a job posting,
and click *Build my plan*.

**Notebook, no install:** open the notebook in
[Google Colab](https://colab.research.google.com/github/GaloReyes00/pathfinder/blob/main/PathFinder.ipynb)
and choose *Runtime > Run all*. It clones this repo and runs each stage.

**On your computer** (Python 3.12; also tested on 3.13):

```bash
git clone https://github.com/GaloReyes00/pathfinder.git
cd pathfinder
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

| To do this | Run |
|---|---|
| Open the app | `streamlit run app.py` |
| Run the tests | `python -m pytest -q` |
| Run the evaluation | `python eval/run_eval.py` |

## What is in the repo

| Path | Contents |
|---|---|
| `app.py` | Streamlit app: profile and job posting in, validated plan out |
| `pathfinder/validator.py` | Rule checker for a plan |
| `pathfinder/planner.py` | CP-SAT planner |
| `pathfinder/skills.py` | Skill extraction from a job posting |
| `pathfinder/matching.py` | Course relevance scores |
| `pathfinder/explain.py` | Explanations for the chosen courses |
| `pathfinder/baseline.py` | LLM-only baseline planner (not written yet) |
| `pathfinder/evaluation.py` | Evaluation metrics |
| `eval/run_eval.py` | Runs the evaluation and writes the CSV files in `eval/` |
| `data/` | Courses, degree requirements, student profiles, job postings, hand labels. See [data/README.md](data/README.md) |
| `tests/` | Automated tests |
| `PathFinder.ipynb` | Colab notebook that runs every stage |

## Evaluation

The evaluation builds a plan for each of the 30 synthetic student profiles (6 target roles, 5
students each) against the job posting for that student's target role.

| Measure | Meaning |
|---|---|
| Invalid plans | Plans with at least one rule violation found by the validator |
| Skill coverage | Share of the posting's extracted skills matched by at least one planned course |
| Gold coverage | The same, judged only from hand labels (`data/posting_skills.json`, `data/course_skills.json`) |
| Extraction precision and recall | `extract_skills()` compared with the hand-labeled skills of each posting |

Results on December 6, 2026 (`python eval/run_eval.py` prints the current numbers):

| System | Profiles | Invalid plans | Avg skill coverage | Avg gold coverage |
|---|---|---|---|---|
| PathFinder | 30 | 0 (0%) | 46.1% | 54.3% |
| LLM-only baseline | not evaluated yet | | | |

Skill extraction against the 65 hand labels: precision 98%, recall 69%.

Coverage counts only the courses in the plan, not courses the student already finished. Some
labeled skills, such as AWS, are not taught by any course in the dataset, so no plan can reach 100%.

## Status and limits

- Skill extraction currently matches a fixed list of 42 skills by keyword. It misses skills that a
  posting describes in other words, which is what the recall number shows. Extraction with a
  language model is planned.
- The LLM-only baseline is not written yet, so there is no comparison row.
- The dataset has 30 courses: the 20 required major courses (59 units) and 10 senior electives,
  from the SFSU Bulletin 2025-2026. The degree needs 15 elective units.
- Plans do not consider which semester a course is offered, class times, or seat availability.
- All student profiles and job postings are synthetic. No real student records are used.
- This is a class project, not an official advising tool. Check any plan with an SFSU advisor.

## Team

| Person | Role | GitHub |
|---|---|---|
| Galo Reyes | Planning and backend: validator, planner, evaluation, app | [GaloReyes00](https://github.com/GaloReyes00) |
| Litton | Curriculum and data: courses, requirements, profiles, postings, labels | [lclc16](https://github.com/lclc16) |
| Delger | Generative AI and UI: skill extraction, matching, explanations, baseline | [924468698](https://github.com/924468698) |
