"""Turn an app's logs into draft exam questions: clean, group, pick."""
import hashlib
import json
import re

import numpy as np

SAME_TOPIC = 0.82      # chosen by reading the groups it made from the sample log
RULES = [   # order matters: the most specific patterns come first
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b", re.I)),
    ("CARD", re.compile(r"\b(?:\d[ -]?){13,18}\d\b")),
    ("AADHAAR", re.compile(r"\b\d{4}[ -]?\d{4}[ -]?\d{4}\b")),
    ("PHONE", re.compile(r"(?<!\w)(?:\+?\d{1,3}[ -]?)?(?:\(?\d{3,5}\)?[ -]?)\d{3}[ -]?\d{2,4}\b")),
    ("NUMBER", re.compile(r"\b\d{7,}\b")),
    ("NAME", re.compile(r"(?i:\b(?:my name is|this is|i am|i'm))\s+([A-Z][a-z]+(?:\s[A-Z][a-z]+)?)\b")),
]


def redact(text: str) -> str:
    """Hide personal details. Names are only caught after phrases like "my name is", so a person still reviews."""
    for label, pattern in RULES:
        if label == "NAME":
            text = pattern.sub(lambda m: m[0].replace(m[1], "[NAME]"), text)
        else:
            text = pattern.sub(f"[{label}]", text)
    return text


def read_logs(text: str) -> list[dict]:
    """Pick out question events. Other lines, such as server messages, are ignored."""
    events = []
    for line in text.splitlines():
        start = line.find("{")
        try:
            event = json.loads(line[start:]) if start >= 0 else None
        except ValueError:
            continue
        if isinstance(event, dict) and event.get("event") == "ask" and isinstance(event.get("question"), str) and event["question"].strip():
            events.append({"question": redact(event["question"].strip())[:500],
                           "answer": redact(event["answer"]) if isinstance(event.get("answer"), str) else None,
                           "pages": [p for p in event.get("passages") or [] if isinstance(p, str)],
                           "score": event.get("top_score") if isinstance(event.get("top_score"), (int, float)) else None})
    return events


def group(vectors: np.ndarray, cut: float = SAME_TOPIC) -> list[list[int]]:
    """Put each question with the first group whose centre is close enough, otherwise start a new group."""
    groups: list[list[int]] = []
    centres: list[np.ndarray] = []
    for i, v in enumerate(vectors):
        scores = [float(c @ v / np.linalg.norm(c)) for c in centres]
        best = int(np.argmax(scores)) if scores else -1
        if best >= 0 and scores[best] >= cut:
            groups[best].append(i)
            centres[best] = centres[best] + v
        else:
            groups.append([i])
            centres.append(v.copy())
    return groups


def draft_cases(events: list[dict], embed, limit: int = 100) -> list[dict]:
    """One draft per topic. Topics where the app struggled come first, then the most asked."""
    if not events:
        return []
    vectors = embed([e["question"] for e in events])
    cases = []
    for members in group(vectors):
        centre = vectors[members].mean(axis=0)
        e = events[max(members, key=lambda i: float(vectors[i] @ centre))]       # the most typical wording
        refused = not e["pages"]
        reason = "the app found nothing" if refused else "common question" if len(members) > 1 else "asked once"
        cases.append({"id": hashlib.sha256(e["question"].lower().encode()).hexdigest()[:12], "question": e["question"],
                      "times_asked": len(members), "reason": reason, "refuse": refused,
                      "pages": list(dict.fromkeys(e["pages"]))[:1], "must_include": "", "seen_answer": e["answer"]})
    cases.sort(key=lambda c: (not c["refuse"], -c["times_asked"]))
    return cases[:limit]
