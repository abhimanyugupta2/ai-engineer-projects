"""Fast tests with a stand-in for the embedding model and for the app being examined."""
import json

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.build import draft_cases, read_logs, redact
from app.exam import compare, mark, sit
from app.judge import kappa
from app.main import SAMPLE, create_app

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


def exam_at(record, cut):
    """The exam marked by the real marker, with a different "not found" cut-off on project 1's recorded scores."""
    results = [{"id": c["id"], "question": c["question"], **mark(c | {"must_include": ""}, {"sources": [{"url": h["page"]} for h in c["hits"] if h["score"] >= cut]})}
               for c in record["cases"]]
    right = sum(r["right"] for r in results)
    return {"score": round(right / len(results), 4), "right": right, "total": len(results), "results": results}


def test_recorded_scores_give_the_known_results():
    record, old = TestClient(create_app(embed, ":memory:", "k")).get("/api/record").json(), json.loads((SAMPLE / "baseline.json").read_text())
    now, broken = exam_at(record, record["now"]), exam_at(record, record["broken"])
    assert now["results"] == old["results"] and now["right"] == record["to_beat"] == 39
    passed, lines = compare(broken, old, record["allow"])
    assert broken["right"] == 27 and not passed and sum("got worse" in x for x in lines) == 12


def test_practice_uses_the_real_clean_up_and_stores_nothing(monkeypatch):
    monkeypatch.setenv("LOAD_SAMPLE", "0")
    c = TestClient(create_app(embed, ":memory:", "k"))
    server_line = json.dumps({"event": "started"})
    r = c.post("/api/practice", json={"lines": ["Leave? call 9876543210", "more leave please", server_line, "How do I bake bread?", line("hotel, a@b.co")]}).json()
    assert r["clean"] == ["Leave? call [PHONE]", "more leave please", None, "How do I bake bread?", "hotel, [EMAIL]"]
    drafts = {d["question"]: d for d in r["drafts"]}
    assert drafts["How do I bake bread?"]["reason"] == "the app found nothing"      # a line of the sample log: the real search result is known
    leave = drafts["Leave? call [PHONE]"]
    assert leave["times_asked"] == 2 and leave["pages"] == [] and not leave["refuse"]
    assert c.get("/api/cases").json() == {"approved": [], "waiting": 0} and c.get("/api/drafts", headers=KEY).json() == []
    assert len(c.get("/api/practice").json()) == 8


def test_practice_limits(monkeypatch):
    c = TestClient(create_app(embed, ":memory:", "k", per_minute=20))
    send = lambda lines: c.post("/api/practice", json={"lines": lines}).status_code
    assert [send(x) for x in ([], ["x"], ["ab"] * 9, ["a" * 301], "ab")] == [422] * 5 and send(["a" * 300] * 8) == 200
    assert c.post("/api/practice", content=b"not json").status_code == 422
    assert c.post("/api/practice", content=b"x" * 12_001).status_code == 413
    c = TestClient(create_app(embed, ":memory:", "k", per_minute=2))
    assert [send(["leave"]) for _ in range(3)] == [200, 200, 429]
    monkeypatch.setenv("TRUST_PROXY", "2")
    c = TestClient(create_app(embed, ":memory:", "k", per_minute=2))
    ask = lambda n, who: c.post("/api/practice", json={"lines": ["leave"]}, headers={"X-Forwarded-For": f"{n}.{n}.{n}.{n}, {who}, 10.0.0.1"}).status_code
    assert [ask(n, "5.5.5.5") for n in range(3)] == [200, 200, 429], "a visitor can't escape by faking the start of the list"
    assert ask(1, "6.6.6.6") == 200
