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

**The LLM parts** (the LLM-only baseline, LLM skill extraction, LLM-written explanations) call a
Hugging Face model and need a token. Everything else runs without one.

```bash
export HF_TOKEN=hf_...            # a Hugging Face token that may call Inference Providers
python eval/run_eval.py           # now also runs the baseline and scores the LLM extractor
export PATHFINDER_USE_HF_LLM=1    # optional: the app and pipeline use the LLM extractor and explanations
```

Without a token the evaluation skips the LLM parts and says so. It never scores a model that could
not be reached as a failed plan. Keep tokens out of the repo: use an environment variable or Colab
Secrets.

## What is in the repo

| Path | Contents |
|---|---|
| `app.py` | Streamlit app: profile and job posting in, validated plan out |
| `pathfinder/validator.py` | Rule checker for a plan |
| `pathfinder/planner.py` | CP-SAT planner |
| `pathfinder/skills.py` | Skill extraction from a job posting: a keyword list, with an optional LLM extractor |
| `pathfinder/matching.py` | Course relevance scores from course skill labels, keywords and sentence embeddings |
| `pathfinder/explain.py` | Explanations for the chosen courses: templates, or LLM-written when switched on |
| `pathfinder/baseline.py` | LLM-only baseline: a language model writes the whole plan with no solver |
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
| Gold coverage | The same, judged from hand labels (`data/posting_skills.json`, `data/course_skills.json`) |
| Extraction precision and recall | A skill extractor compared with the hand-labeled skills of each posting |

`python eval/run_eval.py` prints the current tables and writes them to `eval/results.csv`,
`eval/skill_extraction.csv` and, with a token, `eval/skill_extraction_llm.csv`.

Every PathFinder plan in the evaluation is valid: 0 rule violations across the 30 profiles. That is
the one result that does not depend on any setting below.

How to read the other numbers:

- **The baseline row needs a real model run.** A baseline call that got no answer (no token, a
  network error, a rate limit) is marked `not_run` and left out. Only a model answer that is not a
  usable plan counts as an invalid plan.
- **Keyword extraction scores on these six postings are not a held-out result.** The first keyword
  list scored 98% precision and 69% recall. On December 7 the list was extended with phrases taken
  from the same six postings, which raises recall on them to 100%. That says nothing about new
  postings. The LLM extractor is scored separately, on its own.
- **Gold coverage now favors PathFinder.** Course matching reads `data/course_skills.json`, the same
  course labels gold coverage grades with, so PathFinder optimizes for the measure. The baseline
  does not see those labels.
- **Course matching can differ between machines.** It uses sentence embeddings when the
  `sentence-transformers` model can load and falls back to labels and keywords when it cannot, so
  coverage numbers depend on where the evaluation ran. Set `PATHFINDER_USE_EMBEDDINGS=0` to turn
  embeddings off.
- Coverage counts only the courses in the plan, not courses the student already finished. Some
  labeled skills, such as AWS, are not taught by any course in the dataset, so no plan can reach 100%.

## Status and limits

- Skill extraction uses a keyword list of 42 skills by default. The LLM extractor is optional and
  maps the model's answer back onto the same 42 skill names.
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
