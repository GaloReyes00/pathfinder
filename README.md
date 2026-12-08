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

**Live app:** <https://pathfinder-sfsu.streamlit.app>. It has five tabs:

| Tab | What it shows |
|---|---|
| Build a plan | Pick an example student and a job posting, click *Build my plan*, get a checked plan |
| How it works | The problem, the five steps, the rules the planner cannot break, the dataset |
| PathFinder vs. an LLM alone | Any test student's plan from PathFinder next to the plan an LLM wrote alone, with every broken rule marked |
| Results | The evaluation numbers below, read from the files in `eval/` |
| What we learned | Lessons, limits, next steps, team |

[docs/demo_script.md](docs/demo_script.md) is a click-by-click script for presenting the project from the app.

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

**The LLM parts** (the LLM-only baseline, LLM skill extraction, LLM-written explanations) need a
model to call. Everything else runs without one. The free route is any OpenAI-compatible API, for
example Groq's free plan:

```bash
export PATHFINDER_LLM_BASE_URL=https://api.groq.com/openai/v1
read -s PATHFINDER_LLM_API_KEY && export PATHFINDER_LLM_API_KEY   # paste the key; nothing is shown
python eval/check_llm.py          # lists the model names and tests the setup
export PATHFINDER_LLM_MODEL=...   # one of the listed names
python eval/run_eval.py           # now also runs the baseline and scores the LLM extractor
export PATHFINDER_USE_HF_LLM=1    # optional: the app and pipeline use the LLM extractor and explanations
```

Hugging Face also works (`export HF_TOKEN=hf_...`), but its Inference Providers answer free accounts
with "402 Payment Required" until credits are bought.

Without a model set up, the evaluation skips the LLM parts and says so. It never scores a model that
could not be reached as a failed plan. Keep keys out of the repo: use an environment variable or
Colab Secrets.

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
| `pathfinder/llm.py` | Calls a chat model through any OpenAI-compatible API, with retries on rate limits |
| `pathfinder/evaluation.py` | Evaluation metrics |
| `pathfinder/report.py` | Reads the saved results in `eval/` for the app's tabs and names each broken rule |
| `eval/run_eval.py` | Runs the evaluation and writes the CSV files and `run_info.json` in `eval/` |
| `eval/check_llm.py` | Checks the LLM setup before a long run |
| `data/` | Courses, degree requirements, student profiles, job postings, hand labels. See [data/README.md](data/README.md) |
| `docs/demo_script.md` | Script for presenting the project from the live app |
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
`eval/skill_extraction.csv`, `eval/run_info.json` and, with a model set up, `eval/skill_extraction_llm.csv`.
The app's results tabs read these files, so a run without a model leaves saved LLM-only plans in
place unless you pass `--overwrite`.

### Results (December 7, 2026)

One run on a MacBook Air with sentence embeddings on. The LLM-only baseline is `openai/gpt-oss-120b`
called through Groq's free API (temperature 0.1, low reasoning effort). It gets the same student
profile, job posting, course catalog and degree requirements, and writes the whole plan.

| | PathFinder | LLM alone |
|---|---|---|
| Students evaluated | 30 | 29 |
| Plans that break a rule | 0 (0%) | 21 (72%) |
| Rule violations per plan | 0 | 1.55 (most: 6) |
| Skill coverage | 65.2% | 64.5% |
| Gold coverage | 62.6% | 62.3% |
| Semesters to graduate | 4.17 | 4.52 |

Every PathFinder plan is valid: 0 rule violations across the 30 profiles. That is the one result
that does not depend on any setting below.

What the LLM alone got wrong:

- **Prerequisite order.** Its 21 invalid plans hold 45 violations: 39 prerequisite, 4 too few
  elective units, 1 over the unit limit, 1 course the student had already finished. 37 of the 39
  prerequisite violations put a course in the same semester as its prerequisite (for example CSC 415
  next to CSC 340), although the prompt says prerequisites must be completed in an earlier semester.
- **Longer plans fail more.** All 11 students with fewer than 9 finished courses got an invalid plan.
  Of the 18 students with 9 or more, 8 got a valid one.
- **Valid plans are longer.** The 8 valid LLM plans take 26 semesters in total. PathFinder's plans
  for the same 8 students take 21.
- **Coverage is about the same.** The LLM picks job-relevant courses about as well as PathFinder; it
  loses on the rules.

One student (P21) is left out of the LLM column: the model used its whole answer budget and returned
no answer. On the other 29 students PathFinder's skill coverage is 66.0% and its gold coverage 63.6%.
"Semesters to graduate" counts only semesters that have courses in them: the model padded 9 of its
plans with an empty semester at the end.

Skill extraction, compared with the 65 hand-labeled skills in the six postings:

| Extractor | Precision | Recall |
|---|---|---|
| Keyword list, first version | 98% | 69% |
| Keyword list, extended on December 7 with phrases from these postings | 98% | 100% |
| LLM (`gpt-oss-120b`), answer mapped onto the 42 skill names | 100% | 60% |

The LLM extractor's recall ranges from 30% (Security Engineer) to 71% (Full-Stack Software Engineer).

How to read the numbers:

- **This is one run of one model.** LLM answers vary between runs, and another model may do better
  or worse. The per-student rows are in `eval/results.csv`.
- **A baseline call with no answer is not a failed plan.** A call that got no answer (no token, a
  network error, a rate limit, an empty reply) is marked `not_run` and left out. Only a model answer
  that is not a usable plan counts as an invalid plan.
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
