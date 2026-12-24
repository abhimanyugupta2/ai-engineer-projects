# Project 3: Smart answer cache (LLMOps)

**Live demo: https://answer-cache.onrender.com** (the first visit can take a minute). It shows whether two questions would share a saved answer. No AI service is connected.

AI services charge for every question, even when somebody asked the same thing a minute ago. This sits between
an app and the AI service, remembers answers, and reuses one when a new question means the same thing. An app
starts using it by changing one address, because it speaks the same format as OpenAI's API.

```mermaid
flowchart LR
  A[Your app] --> E{Same words<br/>as before?}
  E -- yes --> H[Saved answer]
  E -- no --> V{Same meaning?<br/>similarity 0.97+}
  V -- yes --> D{Same numbers<br/>and negatives?}
  D -- yes --> H
  D -- no --> L[Ask the AI, save the answer]
  V -- no --> L
```

## Results

**Is "same meaning" right?** 5,000 real question pairs from Quora, labelled by people. The cut-off was chosen on
half and measured on the other half:

| | Result on unseen pairs |
|---|---|
| Reused answers that were right | 92% (159 of 173) |
| Same-meaning pairs it caught | 17% |

My first guess for the cut-off, 0.93, was wrong for 18% of reused answers on the first half. That is why it is measured.

**How much does it save?** 2,000 simulated requests, built from the same pairs:

| How often questions repeat | Exact match only | Exact + meaning | Wrong answers |
|---|---|---|---|
| A little | 28.9% | 29.8% | 0.1% |
| Medium | 50.2% | 50.8% | 0.1% |
| A lot | 73.0% | 73.5% | 0.1% |

- **The saving comes from repetition, not from clever matching.** At a safe cut-off, meaning adds less than one point here.
- This traffic is made up, with two wordings per question. Real people use more wordings, so meaning may help more.
  "Halves the bill" would only be true for traffic that repeats that much. Measure your own with `/api/stats`.

Repeat it with `python -m eval.run`.

## Safety rules

- Answers are shared only between requests with the same key, model, instructions and settings.
- Different numbers ("30 days", "60 days") or an extra "not" always means a new answer.
- Longer chats and tool calls are passed through without caching. Streaming is refused for now.
- Cut-off answers and errors are never saved. If Redis is down, requests still go to the AI service.
- Questions and answers are stored for a day in plain text. Don't use it for personal data without changing that.

## Run it on your PC

```bash
python -m venv .venv
.venv\Scripts\activate        # Mac/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest -q
uvicorn --factory app.main:create_app
```

Open http://localhost:8000 to compare two questions. With Docker, `docker compose up --build` also starts Redis
(then open http://localhost:7860). To use it from an app, set `LLM_BASE_URL` and `CLIENT_KEYS` (see `.env.example`):

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="one-of-your-CLIENT_KEYS")
```

## Known limits

- It compares a question with every saved one in its group, up to 2,000. Larger caches need a vector index.
- A saved answer can be out of date for up to a day. Don't cache questions about live data.
- The "one paid call for simultaneous questions" rule works within one server process.

Built with the help of Claude Code.
