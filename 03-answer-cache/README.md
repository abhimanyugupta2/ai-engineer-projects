# Project 3: Smart answer cache (LLMOps)

**Live demo: https://answer-cache.onrender.com** (the first visit can take a minute). Ask a question, ask it again in
other words, and see whether the answer came from the AI or from memory. You can also test any two questions.

## What you can do on the page

The page is a pond seen from above. A question is a pebble, a saved answer is a lily pad, and distance is difference in meaning.

- **Throw in a question** (tap or drag a stone, or type your own). A frog brings a saved answer back, a bird fetches a new one from
  the AI, and a dragonfly is the small AI that checks questions which are only alike. A flower on a pad is an answer used again.
- **See how alike your questions are.** Distances from the newest question are the real ones (the straight line between the two
  embeddings), except that pads outside the outer ring may be drawn closer when the pond is small.
- **Drag the two rings** to see which pads a looser rule would mix up. This is a what-if, worked out in the browser.
- **Type on two pads** and watch them drift to their real distance. "Decide" gives the full verdict and the reason, rule by rule.
- **Work out a saving** with sliders. It only uses the three simulated results below.
- **Race memory against the AI** with the real waiting times of your own visit.
- **Read the 60 test pairs** below one by one, and switch the small AI off and on.

It only shows your own questions. The numbers come from `POST /api/map`, which takes 2 to 12 short texts
(`{"texts": ["...", "..."]}`) and returns how alike each pair is and whether numbers and negatives match. It makes no AI call, keeps
nothing, and shares its limit per visitor with `/api/compare`.

AI services charge for every question, even when somebody asked the same thing a minute ago. This sits between
an app and the AI service, remembers answers, and reuses one when a new question means the same thing. An app
starts using it by changing one address, because it speaks the same format as OpenAI's API.

```mermaid
flowchart LR
  A[Your app] --> E{Same words<br/>as before?}
  E -- yes --> H[Saved answer]
  E -- no --> D{Same numbers<br/>and negatives?}
  D -- no --> L[Ask the AI, save the answer]
  D -- yes --> V{How similar?}
  V -- 0.97 or more --> H
  V -- below 0.80 --> L
  V -- in between --> S{Small AI: would one<br/>answer fit both?}
  S -- yes --> H
  S -- no --> L
```

## Results

**Does it recognise the same question?** Two tests. 60 short support questions, written for this before seeing any score: 30
rewordings and 30 that only look alike ("unblock my card", "unblock my account"). And 2,500 harder pairs from Quora, labelled by
people and kept aside; everything was chosen on 2,500 others.

| | Similarity score only | With a second opinion from a small AI |
|---|---|---|
| Support questions: rewordings caught | 0 of 30 | **20 of 30** |
| Support questions: look-alikes mixed up | 0 of 30 | 0 of 30 |
| Quora: rewordings caught | 18% | **about 48%** |
| Quora: reused answers that were right | **93%** (169 of 182) | about 79% |

- **The score alone is safe but nearly useless for real rewordings.** "How do I cancel my subscription?" and "I want to stop my
  subscription" score 0.92, and so do "How do I log in?" and "How do I log out?". No cut-off can separate those.
- **A second opinion can**, for a one-word reply instead of a full answer. It is only asked for the closest saved question, when
  the score is between 0.80 and 0.97. If the reply is unclear or doesn't come, the answer is not reused.
- **It also makes more mistakes on hard questions**: "publish a book in Korea" got the answer for "publish a book". Some of the
  "mistakes" look like the same question to me, such as "How can I get rid of lizards at home?" and "How can you get rid of
  lizards?", but not all. **If a wrong answer is costly, leave it off** (`CHECK_MODEL` empty, the default).
- The small AI was Qwen2.5 3B on a PC. The live site uses Qwen3.8 27B, which I haven't measured yet. The Quora numbers with a
  second opinion are worked out from 200 random pairs of the 1,188 that need one.

**Could a better similarity model do it without an AI check?** I tried, on the choosing half only (`eval/candidates.json`). This is the share of
same-meaning pairs caught when at least 92% of reused answers must be right:

| Idea | Caught |
|---|---|
| Today's small model (bge-small) | 18.7% |
| **The same, after removing wording that doesn't matter (used)** | **18.5%** |
| Five other small models | 0% to 14.3% |
| A second model that reads both questions together, five kinds | 0% to 9.6% |
| Trained on the choosing half: similarity, word facts and a second model | 5.3% to 9.0% |

Nothing here beat the simple version, so it stayed. A larger model (nomic-embed-text, in a separate try) caught 20.5%, but
its makers say it learned from Quora text, so that score can't be trusted.

The clean-up step doesn't raise the score on Quora. It stayed because it costs nothing and handles small changes such as
"how do I" and "how will I". People's labels also set a limit: of the 13 wrong reuses with the score alone,
7 look like the same question when read again (by Claude).

**How much does it save?** 2,000 simulated requests, built from the unseen pairs, without second opinions:

| How often questions repeat | Exact match only | Exact + meaning | Wrong answers |
|---|---|---|---|
| A little | 28.9% | 29.8% | 0.1% |
| Medium | 50.2% | 50.7% | 0.0% |
| A lot | 73.0% | 73.5% | 0.0% |

- **The saving comes from repetition, not from clever matching.** At a safe cut-off, meaning adds less than one point here.
- This traffic is made up, with two wordings per question. Measure your own with `/api/stats`.

Repeat it with `python -m eval.run`, `python -m eval.candidates` and `python -m eval.second_opinion`.

## Safety rules

- Answers are shared only between requests with the same key, model, instructions and settings.
- Different numbers ("30 days", "60 days") or an extra "not" always means a new answer.
- Longer chats and tool calls are passed through without caching. Streaming is refused for now.
- Cut-off answers and errors are never saved. If Redis is down, requests still go to the AI service.
- Questions and answers are stored for a day in plain text. Don't use it for personal data without changing that.
- The public demo keeps its answers apart, for one hour. It never shows a visitor what somebody else asked. It has a limit
  per visitor and a daily limit on AI calls.

## Run it on your PC

```bash
python -m venv .venv
.venv\Scripts\activate        # Mac/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest -q
uvicorn --factory app.main:create_app
```

Open http://localhost:8000. Without an AI, the page shows what the cache would do. Set `LLM_BASE_URL` and `LLM_MODEL` (see
`.env.example`) to get answers. With Docker, `docker compose up --build` also starts Redis (then open http://localhost:7860). To use the cache from an
app, set `LLM_BASE_URL` and `CLIENT_KEYS`:

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="one-of-your-CLIENT_KEYS")
```

It needs about 290 MB of memory, and a comparison takes 0.1 to 0.7 seconds on a tenth of a processor.

## Known limits

- Without a second opinion it misses most rewordings; with one it makes more mistakes. It can also mix up swapped words: "things you can do in the USA but not in France"
  and the reverse were wrongly treated as the same question.
- The makers of bge-small don't list all their training data. If it included Quora, real questions would score lower.
- It compares a question with every saved one in its group, up to 2,000. Larger caches need a vector index.
- A saved answer can be out of date for up to a day. Don't cache questions about live data.
- The "one paid call for simultaneous questions" rule and the demo's limits work within one server process. A restart
  resets the limits.

Built with the help of Claude Code.
