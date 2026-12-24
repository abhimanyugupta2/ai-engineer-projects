# Project 1: Handbook search (RAG)

**Live demo: https://handbook-search.onrender.com** (the first visit can take a minute). An answer takes about 6 seconds, nearly all of it for the search, because the free server is slow. When the
free AI limit is used up, it shows the best passages instead of a written answer.

Ask a question in plain English and get an answer from a company handbook, with the page it came from.
If the handbook doesn't say, the app says so. It searches 110 pages of GitLab's public handbook.

```mermaid
flowchart LR
  Q[Question] --> W[AI adds the same question<br/>in policy words, optional]
  W --> K[Keyword search<br/>BM25]
  W --> M[Meaning search<br/>bge-small]
  K --> F[Merge<br/>Reciprocal Rank Fusion]
  M --> F
  F --> R[Rerank top 30<br/>cross-encoder]
  R --> G{Good enough<br/>match?}
  G -- no --> N[Not found]
  G -- yes --> L[LLM writes answer<br/>from top 5 + neighbours]
  L --> C[Check citations]
  C --> A[Answer + sources]
```

## Results

34 questions written without copying the handbook's wording, 2,228 passages, CPU only.

| Version | Right passage first | Right passage in top 5 | MRR@10 | Median time |
|---|---|---|---|---|
| Keywords (BM25) | 26% | 47% | 0.36 | 0.4 ms |
| Meaning (embeddings) | 41% | 71% | 0.55 | 24 ms |
| Both, merged | 44% | 68% | 0.54 | 35 ms |
| Both + reranker | 56% | 74% | 0.64 | 522 ms |
| **Both + reranker + neighbours (used in the app)** | **59%** | **76%** | **0.67** | 510 ms |

- Merging alone did not beat embeddings on top-5 here. The reranker is what helped, at the cost of about half a second.
- "Neighbours" adds the passages just before and after each result. It returns more text, so part of the gain is simply that.
- The "not found" cut-off was chosen on half of the questions. On the other half it accepted 16 of 17 real
  questions and refused 5 of 5 off-topic ones. Those off-topic questions are easy; near-miss questions will be harder.
- The set is small, so differences of a few points between versions are not meaningful.
- The table measures search only. Written answers are measured below.

**Written answers.** Right means it states the key fact and cites a passage that contains it:

| | First version, small AI | After one fix, small AI | Live site, bigger AI |
|---|---|---|---|
| Real questions answered right | 11 of 34 | 19 of 34 | **24 of 34** |
| ...when search had found the right passage | 11 of 25 | 19 of 25 | **24 of 24** |
| Off-topic questions refused | 10 of 10 | 10 of 10 | 10 of 10 |

The small AI is Qwen2.5 3B on a CPU; the live site used gpt-oss-20b on Groq. The fix: the small model often forgot the source
number and the app refused those answers, so the app now looks for a passage that contains every number and most words of the
answer.

**Then search was the only problem left:** all 10 misses were questions whose passage was never found. "We just had a baby" shares
no words with "parental leave". So the AI now first puts the question into policy words, and both versions are searched
(`REWORD=1`):

| | Without | With policy words |
|---|---|---|
| Right passage found, live site | 24 of 34 | **28 of 34** |
| First half / second half of the questions | 12 / 12 of 17 | 14 / 14 of 17 |
| Off-topic questions stopped by the search alone | 10 of 10 | 9 of 10; the AI then has to refuse the tenth |

I have not scored the written answers again since adding this. It costs one more short AI call per question.

Repeat these with `python -m eval.run`, `python -m eval.answers` and `python -m eval.reworded`. Every answer is in the `eval` folder.

## Run it on your PC

```bash
python -m venv .venv
.venv\Scripts\activate        # Mac/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest -q
uvicorn app.main:app
```

Open http://localhost:8000. The first start downloads two small models and indexes the pages, which takes a few minutes.

Without an LLM the app shows the best matching passages. To get written answers from Ollama on your own PC,
set these before starting (PowerShell):

```powershell
$env:LLM_BASE_URL="http://localhost:11434/v1"
$env:LLM_MODEL="llama3.1:8b"
```

With Docker: `docker build -t docs-search .` then `docker run -p 7860:7860 docs-search`.

## Put it online

Step by step: [docs/deploy.md](../docs/deploy.md). Any host that runs a Dockerfile works. Give it at least 1 GB of memory. Set `LLM_BASE_URL`, `LLM_MODEL` and
`LLM_API_KEY` in the host's **secrets** page, never in the code, and `TRUST_PROXY` to the number of proxies that `/health` shows. All settings are in `.env.example`.

## Files

| File | Job |
|---|---|
| `app/ingest.py` | Clean pages and cut them into passages at headings |
| `app/search.py` | Keyword and meaning search, merging, reranking |
| `app/answer.py` | Ask the LLM, then check its citations |
| `app/main.py` | Web server, limits, logs, health page |
| `eval/` | Questions with known answers, and the comparison |

## Known limits

- One server process: rate limits live in memory and reset on restart.
- Each question stands alone; there is no conversation memory.
- Questions using very different words from the handbook can still miss, such as "moving up a level" for "promotion".
- The handbook copy is a snapshot (`data/HANDBOOK_COMMIT`) and is not legal or HR advice.

Handbook text © GitLab B.V., used under the licence in `data/HANDBOOK_LICENSE`. Not affiliated with GitLab.
Built with the help of Claude Code.
