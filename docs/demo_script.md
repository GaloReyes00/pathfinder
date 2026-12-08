# Presenting PathFinder from the live app

The whole presentation runs from the website: <https://pathfinder-sfsu.streamlit.app>.
Target: 8 minutes, then 2 minutes of questions. Each tab is one part of the talk.

## Before class

1. Open the app in Chrome about 10 minutes early. If it says the app is asleep, click the button to
   wake it and wait for it to load.
2. Click **Build my plan** once so the first plan is already warm.
3. Press Cmd and + until the back row can read it (about 125% to 150%).
4. Keep this script open on a phone or a second laptop, not on the projector.
5. Backup if the internet fails: in a terminal, `cd ~/code/pathfinder`, `source .venv/bin/activate`,
   `streamlit run app.py`. The same app opens at `localhost:8501`.

## The talk

| Time | Tab | Speaker | Length |
|---|---|---|---|
| 0:00 | How it works (top half) | Litton | 0:50 |
| 0:50 | How it works (five steps) | Delger | 1:00 |
| 1:50 | Build a plan | Galo | 2:00 |
| 3:50 | PathFinder vs. an LLM alone | Galo | 1:30 |
| 5:20 | Results | Litton | 1:30 |
| 6:50 | What we learned | Delger | 1:00 |
| 7:50 | Questions | everyone | 2:00 |

### 1. How it works, top half (Litton, 50 seconds)

Click the **How it works** tab.

Say:
- "We are Galo, Litton and Delger, and this is PathFinder."
- "The problem: a CS student at SFSU picks 15 units of electives, and nothing connects that choice
  to the job they want. A chatbot can suggest courses that sound right, but a degree plan also has
  to follow every prerequisite, unit limit and degree requirement."
- "PathFinder takes the courses you have finished and a job posting, and gives you a
  semester-by-semester plan to graduation that favors the electives that job asks for."

Scroll to **What it runs on** at the bottom and say:
- "It runs on 30 courses from the SFSU Bulletin: the 20 required major courses and 10 electives.
  We test it on 30 synthetic students and 6 job postings. No real student records."

### 2. How it works, five steps (Delger, 1 minute)

Scroll back up to the five boxes. Point at each one.

Say:
- "One: read the posting and find the skills. We built this two ways, a keyword list of 42 skills
  and an LLM extractor."
- "Two: score every course against those skills, using labels of what each course teaches and
  sentence embeddings."
- "Three: a constraint solver builds the plan. This step uses no AI."
- "Four: a separate validator checks the finished plan and lists every broken rule."
- "Five: explain which job skills each course covers."
- "The idea is language understanding where the input is messy text, and a solver where the answer
  has to be exactly right."

Point at **Rules the planner cannot break** and read two of them.

### 3. Build a plan (Galo, 2 minutes)

Click the **Build a plan** tab.

1. Leave the student on "Start from scratch" and the posting on the short machine learning example.
   Click **Build my plan**.
   - Point at the four numbers: **7 semesters, 74 units, 0 rule violations, 7 of 8 job skills covered**.
   - Scroll to semesters 6 and 7. Say: "It picked Artificial Intelligence, Deep Learning and
     Database Systems, because the posting asks for machine learning and SQL."
2. Scroll up. In **Example job posting**, pick **Security Engineer**. Click **Build my plan** again.
   - The numbers change to **6 semesters, 74 units, 0 rule violations, 8 of 10**.
   - Scroll to semester 6. Say: "Same student, same degree rules, different job. Computer Networks
     is new, and the three machine learning picks are gone."
3. If there is time: in the sidebar, pick example student **P03**. The completed courses fill in.
   Click **Build my plan**. Say: "It skips what the student already finished."

Say: "Every plan this page shows has been checked by the validator before you see it."

If someone asks why the security plan has Theory of Computing and Human-Computer Interaction: the
degree needs 15 elective units, which is five electives, and only two of our ten electives match the
security posting. The planner fills the other three by its tie-break rule, lowest course number first.

### 4. PathFinder vs. an LLM alone (Galo, 1 minute 30)

Click the **PathFinder vs. an LLM alone** tab.

Say: "Why not just ask an LLM for the plan? We tried. We gave the same student, posting, course
catalog and degree rules to a language model and asked for the whole plan. These are its real answers."

1. The first student, **P01**, is already showing. Point at the two sides:
   - PathFinder: 6 semesters, 0 rule violations.
   - The LLM: 7 semesters, **4 rule violations**, listed in red.
   - Scroll to **Semester 5** on the right. Say: "It put Operating Systems in the same semester as
     its prerequisite, Programming Methodology. The prompt says a prerequisite has to be finished in
     an earlier semester. It reads like a good plan, and a student could not actually follow it."
2. In **Student**, pick **P10**. Say: "Here the LLM looks faster, 6 semesters instead of 7. It gets
   there by breaking 6 prerequisite rules."
3. To be fair, pick **P04**. Say: "When a student has only two semesters left, the LLM gets it
   right. The fewer semesters it has to order, the better it does."

### 5. Results (Litton, 1 minute 30)

Click the **Results** tab.

Say:
- "Across all 30 students, PathFinder broke a rule in 0 plans. The LLM alone broke a rule in 21 of
  29. For one student the model returned no answer, so we left that student out instead of counting
  it as a failure."
- "Job skill coverage is about the same, 65 percent each. So the LLM is good at choosing relevant
  courses and bad at keeping the rules."

Scroll to **What the LLM alone got wrong**. Say:
- "37 of its 45 mistakes are the same one: a course in the same semester as its prerequisite."
- "And longer plans fail more. Every student with fewer than 9 courses finished got an invalid plan."

Scroll to **Skill extraction**. Say:
- "Step 1 is our weakest step. Our first keyword list found 69 percent of the skills a person
  labeled. The LLM extractor never named a wrong skill, but found 60 percent. Our extended list
  finds 100 percent, but we tuned it on these same postings, so that is not a fair test."

Point at **How to read these numbers**. Say: "This is one run of one model, on synthetic students."

### 6. What we learned (Delger, 1 minute)

Click the **What we learned** tab.

Say one sentence for each of the three boxes:
- "An LLM alone cannot be trusted with the rules. Rules that must hold belong in a solver."
- "Skill extraction is the weak step, and we still need a fair test on new postings."
- "Our results were not repeatable at first, because ties were broken differently on different
  computers. We fixed it with a tie-break rule."

Then read the **Next steps** list, point at **Team**, and say: "The app is live and the code is
public. We are happy to take questions."

## Likely questions

- **Why a solver instead of an LLM?** We tested it. The LLM alone broke a rule in 21 of 29 plans. A
  solver cannot break a rule it is given.
- **Where is the generative AI?** Three places: an LLM skill extractor, sentence embeddings that
  match skills to courses, and optional LLM-written explanations. The app uses the keyword extractor
  by default because it scored higher on our postings. The LLM-only planner is the system we compare
  against.
- **Which model? Was the comparison fair?** gpt-oss-120b, OpenAI's open model, on Groq's free plan,
  one run. It got the same students, catalog and requirements as PathFinder.
- **Why is skill coverage only 65 percent?** Some skills in the postings, like AWS, are not taught by
  any course in our dataset.
- **Is the data real?** The courses and rules are from the SFSU Bulletin 2025-2026. The students and
  postings are synthetic.
- **What would you do next?** Send the validator's errors back to the LLM and see how many plans it
  can repair, and test skill extraction on postings we did not tune on.
