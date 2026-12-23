"""Sit the exam: ask a running app every approved question and compare with the last accepted score.

    python -m app.exam exam.jsonl http://localhost:8000 --baseline baseline.json
    python -m app.exam exam.jsonl http://localhost:8000 --save baseline.json

Exits with an error if the score falls by more than --allow, so an automatic check can block the change.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import httpx


def mark(case: dict, reply: dict) -> dict:
    """Plain checks only. None means "not applicable"."""
    pages = [s.get("url", "").split("#")[0] for s in reply.get("sources") or []]
    text = reply.get("answer") or ""
    if case["refuse"]:
        return {"right": not pages, "why": "" if not pages else "should have said it doesn't know"}
    wanted = [p.split("#")[0] for p in case["pages"]]
    if wanted and not set(wanted) & set(pages):
        return {"right": False, "why": "the right page was not found"}
    missing = [w for w in case.get("must_include", "").split("|") if w.strip() and not re.search(re.escape(w.strip()), text, re.I)]
    if text and case.get("must_include") and len(missing) == len(case["must_include"].split("|")):
        return {"right": False, "why": "the answer misses the key fact"}
    return {"right": True, "why": ""}


def sit(cases: list[dict], url: str, client: httpx.Client | None = None, pause: float = 0) -> dict:
    client, results = client or httpx.Client(timeout=180), []
    for case in cases:
        for wait in (0, 20, 45):                  # the app may limit how fast one visitor asks
            time.sleep(wait or pause)
            r = client.post(url.rstrip("/") + "/api/ask", json={"question": case["question"]})
            if r.status_code != 429:
                break
        r.raise_for_status()
        results.append({"id": case["id"], "question": case["question"], **mark(case, r.json())})
    right = sum(r["right"] for r in results)
    return {"score": round(right / len(results), 4), "right": right, "total": len(results), "results": results}


def compare(new: dict, old: dict, allow: float) -> tuple[bool, list[str]]:
    """Return (passed, lines to show). Only questions in both exams are compared for changes."""
    before = {r["id"]: r["right"] for r in old["results"]}
    broke = [r for r in new["results"] if before.get(r["id"]) and not r["right"]]
    fixed = [r for r in new["results"] if before.get(r["id"]) is False and r["right"]]
    lines = [f"Before {old['score']:.1%}, now {new['score']:.1%} ({new['right']}/{new['total']})."]
    lines += [f"  got worse: {r['question']} ({r['why']})" for r in broke] + [f"  got better: {r['question']}" for r in fixed]
    return new["score"] >= old["score"] - allow, lines


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("exam"), p.add_argument("url")
    p.add_argument("--baseline"), p.add_argument("--save")
    p.add_argument("--allow", type=float, default=0.03, help="how far the score may fall, 0.03 = 3 points")
    a = p.parse_args()
    cases = [json.loads(line) for line in Path(a.exam).read_text().splitlines() if line.strip()]
    if not cases:
        sys.exit("The exam is empty.")
    result = sit(cases, a.url)
    if a.save:
        Path(a.save).write_text(json.dumps(result, indent=1) + "\n")
    if not a.baseline:
        print(f"{result['right']}/{result['total']} right ({result['score']:.1%})")
        return
    passed, lines = compare(result, json.loads(Path(a.baseline).read_text()), a.allow)
    print("\n".join(lines))
    sys.exit(0 if passed else "The score fell too far. This change should not go live.")


if __name__ == "__main__":
    main()
