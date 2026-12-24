"""Check the written answers with a real LLM. Run: LLM_BASE_URL=... LLM_MODEL=... python -m eval.answers
Or check a running copy of the app: APP_URL=https://... CANDIDATES=<same as there> python -m eval.answers

An answer is counted as right when it contains the key fact and cites a passage that contains the evidence.
"""
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path

import httpx

from app.answer import NOT_FOUND, LLMError, check_citations, plain
from app.main import build_engine, llm_from_env

from .questions import ANSWERABLE, UNANSWERABLE

OUT = Path(__file__).with_name("answers.json")
CUTOFF = -9.25
FACTS = [   # what a right answer must say, in the same order as ANSWERABLE
    r"\b25\b", r"\b25\b", r"twice|double|2x", r"\b30\b", r"\b16\b", r"\bno\b|not required|don't", r"300", r"120",
    r"yes|can|\$?50", r"gas|petrol|fuel", r"20 ?%", r"\$?50|out-of-pocket|actual", r"10,?000|10K", r"\bnot?\b|cannot|can't",
    r"quarter", r"50", r"\bnot?\b|cannot|IT", r"4 ?pm|16:00", r"\b90\b", r"month|arrears", r"183",
    r"manager|vice president|VP|business approval", r"5 ?%?\s?(-|–|to|and)\s?10", r"\bno\b|not", r"10,?000", r"VP|vice president",
    r"3\+?|three", r"caddy", r"6 weeks|six weeks", r"thursday", r"\b90\b", r"5,?000", r"\b30\b", r"\b9\b|nine"]


def ask_app(url: str, question: str) -> tuple[str, list[int]]:
    """The answer from a running copy. Free AI plans have a limit per minute, so wait and try again when it is reached."""
    for _ in range(12):
        r = httpx.post(f"{url}/api/ask", json={"question": question}, timeout=120)
        if r.status_code == 200 and r.json()["answer"]:
            return r.json()["answer"], [s["n"] for s in r.json()["sources"] if s["used"]]
        time.sleep(15)
    sys.exit("The app's AI is not answering. Run again later to continue.")


def main() -> None:
    assert len(FACTS) == len(ANSWERABLE)
    engine, llm, url = build_engine(), llm_from_env(), os.getenv("APP_URL")
    if not llm and not url:
        sys.exit("Set LLM_BASE_URL and LLM_MODEL, or APP_URL, first.")
    model = httpx.get(f"{url}/health", timeout=120).json()["llm"] if url else llm.model
    done = json.loads(OUT.read_text())["cases"] if OUT.exists() else []
    questions = [*((q, e, f) for (q, _, e), f in zip(ANSWERABLE, FACTS)), *((q, None, None) for q in UNANSWERABLE)]
    for question, evidence, fact in questions[len(done):]:       # continues a stopped run
        hits = [engine.with_neighbours(p) for p, s in engine.search(question) if s >= CUTOFF]
        start = time.perf_counter()
        try:
            if url:
                text, used = ask_app(url, question)
            else:
                text, used = check_citations(llm.write(question, hits), hits) if hits else (NOT_FOUND, [])
        except LLMError as error:
            sys.exit(f"The LLM has a problem ({error}). Fix it and run again to continue.")
        case = {"question": question, "answer": text, "seconds": round(time.perf_counter() - start, 1)}
        if evidence:
            holds = [any(e in p.text for e in evidence.split("|")) for p in hits]
            case |= {"evidence_found": any(holds), "refused": text == NOT_FOUND,
                     "right": bool(re.search(fact, re.sub(r"\[\d+\]", "", plain(text)), re.I)) and any(holds[n - 1] for n in used)}
        else:
            case |= {"right": text == NOT_FOUND}
        done.append(case)
        real, off = done[:len(ANSWERABLE)], done[len(ANSWERABLE):]
        found = [c for c in real if c["evidence_found"]]
        summary = {"model": model, "real_questions_right": f"{sum(c['right'] for c in real)}/{len(real)}",
                   "right_when_evidence_was_found": f"{sum(c['right'] for c in found)}/{len(found)}",
                   "refused_real_questions": sum(c["refused"] for c in real),
                   "off_topic_refused": f"{sum(c['right'] for c in off)}/{len(off)}",
                   "median_answer_seconds": statistics.median(c["seconds"] for c in done)}
        OUT.write_text(json.dumps({"summary": summary, "cases": done}, indent=1, ensure_ascii=False) + "\n")
        print("PASS" if case["right"] else "FAIL", question, "->", text[:150].replace("\n", " "), flush=True)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
