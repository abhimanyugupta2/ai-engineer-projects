"""An AI examiner, and a check on the examiner itself.

    LLM_BASE_URL=... LLM_MODEL=... python -m app.judge marked.jsonl

Each line of marked.jsonl: {"question", "reference", "answer", "right": true/false}, where "right" was decided by a
person or a rule. Kappa shows agreement beyond luck: 0 = guessing, 1 = perfect. Below about 0.6, don't trust the judge.
"""
import json
import os
import sys
from pathlib import Path

import httpx

PROMPT = """You mark an exam. Compare the student's answer with the reference text.
Reply YES if the answer gives the fact the question asks for and agrees with the reference.
Reply NO if it is wrong, misses that fact, or says it could not find the answer.
Reply with one word: YES or NO."""


def judge(client: httpx.Client, model: str, case: dict) -> bool:
    text = f"Question: {case['question']}\n\nReference text: {case['reference'][:3000]}\n\nStudent's answer: {case['answer'][:2000]}"
    r = client.post("chat/completions", json={"model": model, "temperature": 0, "max_tokens": 5,
                    "messages": [{"role": "system", "content": PROMPT}, {"role": "user", "content": text}]})
    r.raise_for_status()
    word = r.json()["choices"][0]["message"]["content"].strip().upper()
    if not word.startswith(("YES", "NO")):
        raise ValueError(f"The judge replied {word[:30]!r}")
    return word.startswith("YES")


def kappa(a: list[bool], b: list[bool]) -> float:
    n = len(a)
    seen = sum(x == y for x, y in zip(a, b)) / n
    luck = (sum(a) * sum(b) + (n - sum(a)) * (n - sum(b))) / n ** 2
    return 1.0 if luck == 1 else (seen - luck) / (1 - luck)


def main() -> None:
    cases = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines() if line.strip()]
    key = os.getenv("LLM_API_KEY")
    client = httpx.Client(base_url=os.environ["LLM_BASE_URL"].rstrip("/") + "/", timeout=180, headers={"Authorization": f"Bearer {key}"} if key else {})
    marks = [judge(client, os.environ["LLM_MODEL"], c) for c in cases]
    truth = [c["right"] for c in cases]
    for c, m in zip(cases, marks):
        if m != c["right"]:
            print(f"disagree: judge said {'right' if m else 'wrong'}: {c['question']} -> {c['answer'][:100]!r}")
    print(json.dumps({"model": os.environ["LLM_MODEL"], "cases": len(cases), "agree": sum(m == t for m, t in zip(marks, truth)),
                      "marked_right": sum(truth), "judge_said_right": sum(marks), "kappa": round(kappa(marks, truth), 2)}))


if __name__ == "__main__":
    main()
