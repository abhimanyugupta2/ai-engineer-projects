"""Record what project 1's search finds for every exam question, with its scores. The page uses this to re-mark the exam.

    python sample/record.py ../01-rag-docs-search 877154d      (its commit; needs project 1's packages)

Only the best five passages matter, because project 1 never shows more. Its "not found" cut-off just hides the
low-scoring ones, so these scores give the exact exam result for any cut-off.
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, sys.argv[1])
from app.main import build_engine  # noqa: E402  (project 1's app)
from app.search import words  # noqa: E402

# Written by hand after reading the passages.
NOTES = {"a013d38e7af0": "Look closely: this page does answer it, in 30 days. The exam's answer key lists only one other page, "
                         "so here the exam is wrong, not the search. That is why a person has to check an exam too."}


def closest_line(question: str, text: str) -> str:
    """The line of the passage that shares most words with the question, without Markdown signs."""
    lines = [re.sub(r"^\s*(?:[-*]|\d+\.)\s+|[*`#]|\s+$", "", x) for x in re.split(r"\n+|(?<=[.!?])\s+", text)]
    lines = [x for x in lines if len(x) > 25] or [text]
    best = max(lines, key=lambda x: len(set(words(x)) & set(words(question))))
    return best if len(best) <= 200 else best[:200].rsplit(" ", 1)[0] + " …"


engine, cases = build_engine(), []
for case in map(json.loads, (HERE / "exam.jsonl").read_text().splitlines()):
    hits, seen = [], set()
    for p, score in engine.search(case["question"], k=5):
        page = p.url.split("#")[0]
        hits.append({"page": page, "title": p.title, "part": p.heading.split(" > ")[-1], "score": round(score, 3)}
                    | ({} if page in seen else {"line": closest_line(case["question"], p.text)}))     # one line per page is enough
        seen.add(page)
    cases.append({"id": case["id"], "hits": hits} | ({"note": NOTES[case["id"]]} if case["id"] in NOTES else {}))
top = json.dumps({"project_1_commit": sys.argv[2], "now": -9.25, "broken": -3}, indent=1)[:-2]
rows = ",\n".join("  " + json.dumps(c, ensure_ascii=False) for c in cases)
(HERE / "search-record.json").write_text(f'{top},\n "cases": [\n{rows}\n ]\n}}\n')
