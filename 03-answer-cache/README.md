# Project 3: Smart answer cache (LLMOps)

**Live demo: https://answer-cache.onrender.com** (the first visit can take a minute). Ask a question, ask it again with
small changes, and see whether the answer came from the AI or from memory. You can also test any two questions.

AI services charge for every question, even when somebody asked the same thing a minute ago. This sits between
an app and the AI service, remembers answers, and reuses one when a new question means the same thing. An app
starts using it by changing one address, because it speaks the same format as OpenAI's API.

```mermaid
flowchart LR
  A[Your app] --> E{Same words<br/>as before?}
  E -- yes --> H[Saved answer]
  E -- no --> C[Remove wording that<br/>doesn't matter]
  C --> V{Same meaning?<br/>similarity 0.97+}
  V -- yes --> D{Same numbers<br/>and negatives?}
  D -- yes --> H
  D -- no --> L[Ask the AI, save the answer]
  V -- no --> L
```

## Results

**Is "same meaning" right?** 5,000 real question pairs from Quora, labelled by people. Everything was chosen on one
half and measured once on the other half. We also wrote 60 short support questions, before seeing any score on them:

| | Unseen Quora pairs | Our own 60 pairs |
|---|---|---|
| Reused answers that were right | 93% (169 of 182) | nothing was reused |
| Same-meaning pairs it caught | 18% | 0 of 30 |
| Different pairs it mixed up | 13 | 0 of 30 |

**It is safe, but it misses most rewordings.** "How do I reset it?" and "how will i reset it" share an answer. "How do I
upgrade my plan?" and "How can I move to a higher plan?" do not.

**Could a better model fix that?** I tried, on the choosing half only (`eval/candidates.json`). This is the share of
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
"how do I" and "how will I". People's labels also set a limit: of the 13 "wrong" answers above, 7 look like the same
question when read again (by Claude).

**How much does it save?** 2,000 simulated requests, built from the unseen pairs:

| How often questions repeat | Exact match only | Exact + meaning | Wrong answers |
|---|---|---|---|
| A little | 28.9% | 29.8% | 0.1% |
| Medium | 50.2% | 50.7% | 0.0% |
| A lot | 73.0% | 73.5% | 0.0% |

- **The saving comes from repetition, not from clever matching.** At a safe cut-off, meaning adds less than one point here.
- This traffic is made up, with two wordings per question. Measure your own with `/api/stats`.

Repeat it with `python -m eval.run` and `python -m eval.candidates`.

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

Open http://localhost:8000 to compare two questions. Set `LLM_BASE_URL` and `LLM_MODEL` (see `.env.example`) to turn on the
demo. With Docker, `docker compose up --build` also starts Redis (then open http://localhost:7860). To use the cache from an
app, set `LLM_BASE_URL` and `CLIENT_KEYS`:

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="one-of-your-CLIENT_KEYS")
```

It needs about 290 MB of memory, and a comparison takes 0.1 to 0.7 seconds on a tenth of a processor.

## Known limits

- It misses most rewordings, as shown above. It can also mix up swapped words: "things you can do in the USA but not in France"
  and the reverse were wrongly treated as the same question.
- The makers of bge-small don't list all their training data. If it included Quora, real questions would score lower.
- It compares a question with every saved one in its group, up to 2,000. Larger caches need a vector index.
- A saved answer can be out of date for up to a day. Don't cache questions about live data.
- The "one paid call for simultaneous questions" rule and the demo's limits work within one server process. A restart
  resets the limits.

Built with the help of Claude Code.
