# PathFinder data

| File | Contents | Used by |
|---|---|---|
| `courses.json` | 30 SFSU courses: all 20 required major courses (59 units) plus 10 senior electives. SFSU Bulletin 2025-2026 snapshot. | planner, validator, matching |
| `requirements.json` | Required courses, qualifying electives, 15 elective units | planner, validator |
| `profiles.json` | 30 synthetic students (P01-P30), 5 per target role | evaluation |
| `job_postings.json` | One job posting per target role (6 roles) | evaluation, demo |
| `posting_skills.json` | Hand-labeled gold skills for each posting (65 labels) | skill-extraction precision/recall (O2) |
| `course_skills.json` | Hand-labeled skills each course teaches | independent skill-coverage check |

No real student records are used.

## Profiles

Each of the 6 roles has 5 students at different points in the degree: brand new, one semester done, first year done, partway through lower division, transfer with or without physics II, junior, or senior. Unit caps range from 9 (part-time) to 16. Each profile's `semesters` limit was set with the planner: the fewest semesters a valid plan needs, plus 0 to 2 spare. The 11 profiles with no spare semester are deliberately tight, because that is where a plan written by an LLM is most likely to break a rule.

## Job postings

The postings are synthetic composites. The team wrote them in the style of real entry-level postings, and they name no real company. Skills are phrased the way real postings phrase them ("deep neural nets", "OS internals", "networking basics") rather than with the exact skill-vocabulary words, so extraction is a real test. `role` matches `target_role` in `profiles.json` exactly.

## Labeling rules

- **`posting_skills.json`:** a skill from `SKILL_VOCABULARY` (pathfinder/skills.py) is labeled when the posting requires or prefers it, judged by meaning rather than wording. "Nice to have" counts. Tools outside the vocabulary (TypeScript, Swift, Kotlin) are not labeled. "React Native" is not counted as React.
- **`course_skills.json`:** a skill is labeled only when the course description clearly supports it. Labels are conservative, so this check slightly underestimates coverage.

Baseline result with the keyword extractor: precision 0.98, recall 0.69 on the 65 gold labels.
