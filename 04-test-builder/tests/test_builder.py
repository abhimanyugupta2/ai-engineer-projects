"""Fast tests with a stand-in for the embedding model and for the app being examined."""
import json

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.build import draft_cases, read_logs, redact
from app.exam import compare, mark, sit
from app.judge import kappa
from app.main import create_app

KEY = {"X-Review-Key": "k"}


def embed(texts):
    topics = ["leave", "hotel", "bread"]
    return np.array([[1.0 if t in x.lower() else 0.0 for t in topics] + [0.01] for x in texts])


def line(question, pages=("https://h/leave",), answer=None):
    return json.dumps({"event": "ask", "question": question, "passages": list(pages), "answer": answer})


@pytest.mark.parametrize("raw,clean", [
    ("mail me at a.b+c@mail.co.in please", "mail me at [EMAIL] please"), ("My PAN is ABCDE1234F.", "My PAN is [PAN]."),
    ("aadhaar 1234 5678 9012", "aadhaar [AADHAAR]"), ("card 4111 1111 1111 1111 lost", "card [CARD] lost"),
    ("call +91 98765 43210", "call [PHONE]"), ("call 9876543210 now", "call [PHONE] now"), ("My name is Asha Rao, hi", "My name is [NAME], hi"),
    ("Is 300 USD ok for 2 nights in 2025?", "Is 300 USD ok for 2 nights in 2025?"), ("I'm travelling on 2025-01-31", "I'm travelling on 2025-01-31"),
    ("is $10,000 enough? 16 weeks?", "is $10,000 enough? 16 weeks?")])
def test_redaction(raw, clean):
    assert redact(raw) == clean


def test_drafts_group_topics_and_put_failures_first():
    log = "\n".join(["INFO: started", "{broken", '{"event":"other"}', '{"event":"ask","question":5}', line("How much leave?"), line("leave please, a@b.co"), line("hotel cost"), line("bake bread", [])])
    cases = draft_cases(read_logs(log), embed)
    assert [(c["question"], c["times_asked"], c["refuse"]) for c in cases] == [("bake bread", 1, True), ("How much leave?", 2, False), ("hotel cost", 1, False)]
    assert draft_cases([], embed) == []


CASE = {"id": "1", "question": "q", "refuse": False, "pages": ["https://h/leave#x"], "must_include": "16 weeks | sixteen"}


@pytest.mark.parametrize("case,urls,answer,right", [
    ({}, ["https://h/leave#other"], "It is Sixteen weeks", True), ({}, ["https://h/leave"], "It is 9", False), ({}, ["https://h/leave"], None, True),
    ({}, ["https://h/hotel"], "16 weeks", False), ({"refuse": True}, [], "not found", True), ({"refuse": True}, ["https://h/x"], "sure", False)])
def test_marking(case, urls, answer, right):
    assert mark(CASE | case, {"answer": answer, "sources": [{"url": u} for u in urls]})["right"] is right


def test_exam_blocks_a_drop():
    def exam(found):
        client = httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json={"answer": None, "sources": [{"url": found}]})))
        return sit([CASE], "http://app", client)
    good, bad = exam("https://h/leave"), exam("https://h/hotel")
    assert compare(good, bad, 0.03)[0] and compare(good, good, 0.03)[0]
    passed, lines = compare(bad, good, 0.03)
    assert not passed and "got worse" in lines[1]


def test_kappa():
    assert kappa([True, False], [True, False]) == 1
    assert kappa([True, True, False, False], [True, False, True, False]) == 0


def test_review_flow(tmp_path, monkeypatch):
    monkeypatch.setenv("LOAD_SAMPLE", "0")
    c = TestClient(create_app(embed, str(tmp_path / "x.db"), "k"))
    log = "\n".join([line("How much leave?"), line("bake bread", [])])
    assert c.post("/api/logs", content=log).status_code == c.get("/api/drafts").status_code == 401
    assert c.post("/api/logs", content=log, headers=KEY).json() == {"questions_read": 2, "topics": 2, "new_drafts": 2}
    bread, leave = c.get("/api/drafts", headers=KEY).json()
    send = lambda case, **b: c.post(f"/api/cases/{case['id']}", headers=KEY, json={"keep": True, "question": case["question"], "refuse": False, **b})
    assert send(leave).status_code == 400
    assert send(leave, page="https://h/leave").status_code == 200 and send(bread, keep=False).status_code == 200
    assert send(leave, page="x").status_code == 404
    assert [json.loads(x)["question"] for x in c.get("/exam.jsonl").text.splitlines()] == ["How much leave?"]
    assert c.post("/api/logs", content=log, headers=KEY).json()["new_drafts"] == 0
    assert c.post("/api/logs", content=b"x" * 5_000_001, headers=KEY).status_code == 413
    assert c.get("/").status_code == c.get("/health").status_code == 200


def test_starts_with_the_sample_log():
    with TestClient(create_app(embed, ":memory:", "k")) as c:
        assert c.get("/api/drafts", headers=KEY).json()
        assert len(c.get("/api/cases").json()["approved"]) == len(c.get("/exam.jsonl").text.splitlines()) == 44
