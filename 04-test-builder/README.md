# Project 4: Test builder (evals)

**Live demo: https://test-builder-p2h5.onrender.com** (the first visit can take a minute). It shows the approved exam. Reviewing drafts needs a key.

Reads the questions people really asked an AI app and turns them into an exam. Whenever the app changes, it sits the
exam again. If the score drops, the change is blocked.

```mermaid
flowchart LR
  L[App logs] --> H[Hide personal<br/>details]
  H --> G[Group similar<br/>questions]
  G --> P[One draft per topic,<br/>failures first]
  P --> R[A person reviews]
  R --> E[Exam]
  E --> S{Score fell?}
  S -- no --> OK[Change may go live]
  S -- yes --> X[Change is blocked]
```

## Results on project 1 (handbook search)

| Version of project 1 | Exam score | Outcome |
|---|---|---|
| Current | 88.6% (39 of 44) | Saved as the score to beat |
| Broken on purpose (cut-off for "not found" set too strict) | 61.4% (27 of 44) | Blocked, with the 12 questions that got worse |

- The exam in `sample/exam.jsonl` has 34 questions with a known right page and 10 the handbook doesn't cover. They come
  from project 1's answer key. It checks that the right *page* was found, not that a written answer is right.
- The sample log is real output of project 1, but the visitors were simulated and the personal details in it are invented.

GitHub runs this exam automatically when project 1 changes (`.github/workflows/04-exam-gate.yml`).

## Run it on your PC

```bash
python -m venv .venv
.venv\Scripts\activate        # Mac/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest -q
```

Set `REVIEW_KEY` to any password, then start the review page:

```powershell
$env:REVIEW_KEY="choose-a-password"
uvicorn --factory app.main:create_app
```

Open http://localhost:8000, review the drafts and download the exam. To sit it, start project 1 on another port and run:

```bash
python -m app.exam sample/exam.jsonl http://localhost:8001 --baseline sample/baseline.json
```

`--save` stores a new score to beat. `python -m app.judge` tests how far an AI examiner can be trusted (see the file).

## Known limits

- Hiding personal details uses patterns (email, phone, PAN, Aadhaar, card numbers). Names are only caught after
  phrases such as "my name is". That is why a person reviews every draft.
- It understands project 1's logs. Project 2 does not log what customers write, on purpose.
- One shared review password, and one server process.

Built with the help of Claude Code.
