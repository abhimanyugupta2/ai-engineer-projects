"""Does also searching in policy words help? Asks a live site that has REWORD=1 for search results only.

    APP_URL=https://... python -m eval.reworded

"Found" means a passage with the answer is among the results. Compare with evidence_found in eval/answers.json,
which was measured on the same site without rewording. It continues a stopped run from eval/reworded.json.
"""
import json
import os
import time
from pathlib import Path

import httpx

from .questions import ANSWERABLE, UNANSWERABLE

OUT = Path(__file__).with_name("reworded.json")


def search(question: str) -> dict:
    for _ in range(12):
        reply = httpx.post(os.environ["APP_URL"] + "/api/ask", json={"question": question, "write": False}, timeout=120)
        # Off-topic questions are rightly not reworded, so for those an empty one is accepted.
        if reply.status_code == 200 and (reply.json()["searched_for"] or question in UNANSWERABLE):
            return reply.json()
        time.sleep(10)          # the site or its free AI said "too many"
    raise SystemExit("No reworded question came back. Is REWORD=1 set? Run this again later to continue.")


def main() -> None:
    cases = json.loads(OUT.read_text())["cases"] if OUT.exists() else {}
    evidence = {question: parts for question, _, parts in ANSWERABLE}
    for question in [*evidence, *UNANSWERABLE]:
        if question not in cases:
            got = search(question)
            texts = [s["text"] for s in got["sources"]]
            found = any(part in text for part in evidence[question].split("|") for text in texts) if question in evidence else None
            cases[question] = {"reworded": got["searched_for"], "found": found, "passages": len(texts), "search_ms": got["timing"]["search_ms"]}
            OUT.write_text(json.dumps({"cases": cases}, indent=1) + "\n")
    before = {c["question"]: c["evidence_found"] for c in json.loads(OUT.with_name("answers.json").read_text())["cases"] if c["question"] in evidence}
    summary = {"found_before": f"{sum(before.values())}/{len(before)}", "found": f"{sum(bool(cases[q]['found']) for q in evidence)}/{len(evidence)}",
               "off_topic_refused_by_search_alone": f"{sum(cases[q]['passages'] == 0 for q in UNANSWERABLE)}/{len(UNANSWERABLE)}"}
    for name, part in (("first_half", list(evidence)[::2]), ("second_half", list(evidence)[1::2])):
        summary[name] = f"{sum(before[q] for q in part)} -> {sum(bool(cases[q]['found']) for q in part)} of {len(part)}"
    OUT.write_text(json.dumps({"summary": summary, "cases": cases}, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
