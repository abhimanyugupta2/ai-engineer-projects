# Project 4: Test builder (evals)

**Live demo: https://test-builder-p2h5.onrender.com** (the first visit can take a minute). Anyone can mark the exam and try the clean-up. Reviewing the real drafts needs a key.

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

## What you can do on the page

The page is a teacher's desk, and your mouse is a red pen.

- **Mark it yourself.** Ten real exam questions with what the handbook search really found. Draw a tick or a cross (or press a
  button) and compare with the real marking.
- **Break the AI.** Turn a dial to change the search's "not found" cut-off. All 44 questions are marked again from recorded scores,
  and the school gate shuts when the score falls too far.
- **Make a test from messy messages.** Type or pick up to 8 lines. The app's own code blacks out the personal details and drafts the
  questions. Nothing is stored.
- **Keep or reject.** Practise reviewing with eight real drafts, and download the exam you made. This stays on your screen.
- **The owner's drawer.** The real review: open the drafts, add a log file, with the key.

## Results on project 1 (handbook search)

| Version of project 1 | Exam score | Outcome |
|---|---|---|
| Current | 88.6% (39 of 44) | Saved as the score to beat |
| Broken on purpose (cut-off for "not found" set too strict) | 61.4% (27 of 44) | Blocked, with the 12 questions that got worse |

- The exam in `sample/exam.jsonl` has 34 questions with a known right page and 10 the handbook doesn't cover. They come
  from project 1's answer key. It checks that the right *page* was found, not that a written answer is right.
- The sample log is real output of project 1, but the visitors were simulated and the personal details in it are invented.
- One of the five misses is the exam's fault: for "How far back can I correct a mistake in my logged vacation?" the search found a page
  with the answer, but the answer key lists only another page. The page shows this, and the score is left as it was.

**Where the dial's numbers come from.** `sample/record.py` ran project 1 (commit 877154d) and saved the best five passages and their scores
for every question in `sample/search-record.json`. At today's cut-off (-9.25) they give the same 44 marks as the saved result. A cut-off
of -3 gives 27 of 44 and the same 12 questions as a real run with that setting. A slightly looser cut-off (-10 to -9.5) would get 40 of 44, but
picking a setting because it suits the exam would be cheating.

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

`--save` stores a new score to beat. After changing project 1's search, run `python sample/record.py ../01-rag-docs-search <commit>` too, so the
page shows the new scores. `python -m app.judge` tests how far an AI examiner can be trusted (see the file).

## Settings and endpoints for visitors

| Setting | Meaning |
|---|---|
| `RATE_LIMIT` | Tries of the messy-messages tool per visitor per minute (10) |
| `TRUST_PROXY` | How many proxies the host has in front of the app, so the limit counts each visitor. 3 on Render, 0 on your PC |

| Endpoint | What it does |
|---|---|
| `POST /api/practice` | `{"lines": [...]}`, 1 to 8 lines of 2 to 300 characters. Returns the cleaned lines and the drafts. Stores and logs nothing |
| `GET /api/practice` | The eight practice drafts |
| `GET /api/record` | The exam with the recorded search scores |

## Known limits

- Hiding personal details uses patterns (email, phone, PAN, Aadhaar, card numbers). Names are only caught after
  phrases such as "my name is". That is why a person reviews every draft.
- It understands project 1's logs. Project 2 does not log what customers write, on purpose.
- One shared review password, and one server process.

Built with the help of Claude Code.
