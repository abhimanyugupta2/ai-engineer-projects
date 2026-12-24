"""Tests with stand-ins for the AI service, the embedding model and Redis. No network needed."""
import json
import threading
import time

import fakeredis
import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.cache import MemoryStore, RedisStore, plain, same_details
from app.main import create_app

VECTORS = {"reset": [1, 0, 0], "change": [0.98, 0.2, 0], "weather": [0, 0, 1]}


def embed(texts):
    v = np.array([next((v for word, v in VECTORS.items() if word in t.lower()), [0, 1, 0]) for t in texts], np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


class Upstream:
    def __init__(self, status=200, finish="stop", wait=0, text="answer {}", full=None):
        self.calls, self.status, self.finish, self.wait, self.text, self.full = [], status, finish, wait, text, full

    def client(self):
        def handle(request):
            self.calls.append(json.loads(request.content))
            time.sleep(self.wait)
            if self.status != 200 or self.calls[-1]["model"] == self.full:
                return httpx.Response(429 if self.full else self.status, json={"error": "busy"})
            return httpx.Response(200, json={"choices": [{"message": {"content": self.text.format(len(self.calls))}, "finish_reason": self.finish}],
                                             "usage": {"total_tokens": 100}})
        return httpx.Client(transport=httpx.MockTransport(handle), base_url="http://ai/v1/")


@pytest.fixture(params=["memory", "redis"])
def store(request):
    return MemoryStore() if request.param == "memory" else RedisStore(fakeredis.FakeRedis())


def app(up, store=None, **options):
    return TestClient(create_app(embed, store or MemoryStore(), up.client(), "a,b", **options))


def ask(c, text, key="a", system=None, **extra):
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": text}]
    return c.post("/v1/chat/completions", json={"model": "m", "messages": messages, **extra}, headers={"Authorization": f"Bearer {key}"})


def test_miss_exact_similar_and_stats(store):
    up = Upstream()
    c = app(up, store)
    results = [ask(c, q) for q in ("How do I reset my password?", "how do i  RESET my password", "How do I change my password?", "What is the weather?")]
    assert [r.headers["x-cache"] for r in results] == ["miss", "exact", "similar", "miss"]
    assert results[2].json()["choices"][0]["message"]["content"] == "answer 1" and len(up.calls) == 2
    assert c.get("/api/stats").json() == {"miss": 2, "exact": 1, "similar": 1, "tokens_saved": 200, "tokens_paid": 200, "hit_rate": 0.5}


def test_answers_are_never_shared_across_callers_or_settings():
    up = Upstream()
    c = app(up)
    q = "How do I reset my password?"
    for r in (ask(c, q), ask(c, q, key="b"), ask(c, q, system="Answer in Hindi"), ask(c, q, temperature=1), ask(c, q, model="other")):
        assert r.headers["x-cache"] == "miss"


@pytest.mark.parametrize("a,b,same", [
    ("refund after 30 days", "refund after 60 days", False), ("Can I travel?", "Can I not travel?", False),
    ("Why doesn’t it work", "why doesn't it work", True), ("Why dont you ship", "Why do you ship", False), ("Pay 1,000 now", "pay now 1,000", True)])
def test_details(a, b, same):
    assert same_details(a, b) is same


def test_wording_that_does_not_matter_is_removed():
    assert plain("How do I reset my password?") == plain("  how will I reset my PASSWORD") == "how to reset my password"
    assert plain("What’s the fee, please?") == "what is the fee please" and plain("?!") == "?"
    assert plain("I can't pay 1,000.50") == "i can not pay 1,000.50" != plain("I can pay 1,000.50")


def test_chats_and_tools_skip_the_cache():
    up = Upstream()
    c = app(up)
    chat = {"model": "m", "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}, {"role": "user", "content": "yes"}]}
    for _ in range(2):
        assert c.post("/v1/chat/completions", json=chat, headers={"Authorization": "Bearer a"}).headers["x-cache"] == "skipped"
    assert ask(c, "reset", tools=[{"type": "function"}]).headers["x-cache"] == "skipped"
    assert len(up.calls) == 3 and ask(c, "reset", stream=True).status_code == 400


@pytest.mark.parametrize("up", [Upstream(status=429), Upstream(finish="length")])
def test_errors_and_cut_off_answers_are_not_stored(up):
    c = app(up)
    ask(c, "reset"), ask(c, "reset")
    assert len(up.calls) == 2


def test_old_and_extra_entries_go_away(store):
    for i in range(4):
        store.save("s", str(i), {"n": i}, 60, 2)
        time.sleep(0.002)
    assert set(store.load("s")) == {"2", "3"}
    store.save("t", "x", {}, 1, 2)
    time.sleep(1.1)
    assert store.load("t") == {}


def test_broken_cache_does_not_break_the_app():
    class Broken:
        def __getattr__(self, name):
            raise ConnectionError
    assert ask(app(Upstream(), Broken()), "reset").status_code == 200


def test_same_question_at_once_is_paid_once():
    up = Upstream(wait=0.2)
    c = app(up)
    threads = [threading.Thread(target=ask, args=(c, "reset")) for _ in range(5)]
    [t.start() for t in threads], [t.join() for t in threads]
    assert len(up.calls) == 1


def test_keys_compare_page_and_limit():
    c = app(Upstream(), per_minute=2)
    assert ask(c, "reset", key="wrong").status_code == 401
    body = {"first": "reset 30", "second": "reset 60"}
    assert c.post("/api/compare", json=body).json()["reuse"] is False
    c.post("/api/compare", json=body)
    assert c.post("/api/compare", json=body).status_code == 429
    assert c.get("/").status_code == c.get("/health").status_code == 200


def test_map_gives_every_pair_without_the_ai_and_keeps_nothing():
    up = Upstream()
    c = app(up, demo_model="m")
    d = c.post("/api/map", json={"texts": ["reset 30", "change 30", "weather", "not reset 30"]}).json()
    assert [[round(x, 2) for x in row] for row in d["scores"]] == [[1, 0.98, 0, 1], [0.98, 1, 0, 0.98], [0, 0, 1, 0], [1, 0.98, 0, 1]]
    assert d["same_details"][0] == [True, True, False, False] and set(d) == {"scores", "same_details"}
    assert not up.calls and demo(c, "reset 30").json()["from"] == "ai"                         # so the map did not save the question


@pytest.mark.parametrize("texts", [["only one"], ["a"] * 13, ["a", ""], ["a", "b" * 301], "a, b", None])
def test_map_refuses_too_few_too_many_or_too_long(texts):
    assert app(Upstream()).post("/api/map", json={"texts": texts}).status_code == 422


def test_map_and_compare_share_one_limit_per_visitor():
    c = app(Upstream(), per_minute=2)
    texts, pair = {"texts": ["reset", "weather"]}, {"first": "reset", "second": "weather"}
    assert [c.post("/api/map", json=texts).status_code, c.post("/api/compare", json=pair).status_code, c.post("/api/map", json=texts).status_code] == [200, 200, 429]


def test_page_gets_the_rules_this_server_uses(monkeypatch):
    assert 'data-check="off" data-same="0.97" data-maybe="0.8"' in app(Upstream()).get("/").text
    monkeypatch.setenv("CHECK_MODEL", "judge")
    monkeypatch.setenv("THRESHOLD", "0.95")
    monkeypatch.setenv("MAYBE", "0.7")
    assert 'data-check="on" data-same="0.95" data-maybe="0.7"' in app(Upstream()).get("/").text


def demo(c, question):
    return c.post("/api/demo", json={"question": question})


def test_demo_answers_from_memory_and_keeps_other_questions_private(store):
    up = Upstream()
    c = app(up, store, demo_model="m")
    first, again, other = [demo(c, q).json() for q in ("How do I reset my password?", "I must change my password", "What is the weather?")]
    assert (first["from"], first["match"], first["saved"]) == ("ai", "none", True)
    assert (again["from"], again["match"], again["answer"]) == ("memory", "similar", "answer 1") and other["from"] == "ai"
    assert set(again) == {"answer", "from", "match", "saved", "ms"} and len(up.calls) == 2      # no trace of the first question
    assert up.calls[0]["model"] == "m" and up.calls[0]["max_tokens"] <= 300 and up.calls[0]["messages"][0]["role"] == "system"
    assert c.get("/api/stats").json()["hit_rate"] is None                                       # not mixed with real customers


def test_demo_answers_expire_after_an_hour():
    class Spy(MemoryStore):
        def save(self, scope, key, entry, ttl, limit):
            self.ttl = ttl
    store = Spy()
    demo(app(Upstream(), store, demo_model="m"), "reset")
    assert store.ttl == 3600


def test_demo_limits():
    up = Upstream()
    c = app(up, demo_model="m", demo_per_minute=4, demo_daily=1)
    assert demo(c, "reset").status_code == 200
    r = demo(c, "weather")
    assert r.status_code == 429 and "today" in r.json()["detail"] and len(up.calls) == 1
    assert demo(c, "reset").json()["from"] == "memory"                     # saved answers still work
    assert demo(c, " ?! ").status_code == 400
    assert demo(c, "reset").status_code == 429


@pytest.mark.parametrize("up,status,words", [(Upstream(status=429), 429, "free AI limit was reached"), (Upstream(status=500), 502, "did not answer"),
                                             (Upstream(text=""), 502, "did not answer")])
def test_demo_says_what_went_wrong(up, status, words):
    c = app(up, demo_model="m")
    r = demo(c, "reset")
    assert r.status_code == status and words in r.json()["detail"]
    demo(c, "reset")
    assert len(up.calls) == 2                                              # and nothing was saved


def test_demo_with_a_model_that_thinks_and_a_cut_off_answer(monkeypatch):
    monkeypatch.setenv("LLM_REASONING_EFFORT", "low")
    up = Upstream(finish="length")
    r = demo(app(up, demo_model="m"), "reset").json()
    assert (r["from"], r["saved"]) == ("ai", False)
    assert up.calls[0]["reasoning_effort"] == "low" and up.calls[0]["max_tokens"] > 1000


def test_page_shows_the_demo_only_when_an_ai_is_connected():
    on, off = app(Upstream(), demo_model="m"), app(Upstream())
    assert 'data-demo="on"' in on.get("/").text and on.get("/health").json()["demo"] is True
    assert 'data-demo="off"' in off.get("/").text and demo(off, "reset").status_code == 503


@pytest.mark.parametrize("proxies,way", [("1", "9.9.9.{n}, {visitor}"), ("3", "9.9.9.{n}, {visitor}, 6.6.6.6, 10.0.0.{n}")])
def test_limit_is_per_visitor_behind_proxies(monkeypatch, proxies, way):
    monkeypatch.setenv("TRUST_PROXY", proxies)
    c = app(Upstream(), demo_model="m", demo_per_minute=1)

    def ask_from(visitor, n):
        return c.post("/api/demo", json={"question": "reset"}, headers={"X-Forwarded-For": way.format(visitor=visitor, n=n)}).status_code
    assert [ask_from("1.1.1.1", 1), ask_from("1.1.1.1", 2), ask_from("2.2.2.2", 3)] == [200, 429, 200]     # a made-up start doesn't help
    assert c.get("/health", headers={"X-Forwarded-For": "a, b, c"}).json()["proxies"] == 3 and c.get("/health").json()["proxies"] == 0


def test_backup_model_takes_over_at_the_limit(monkeypatch):
    monkeypatch.setenv("LLM_REASONING_EFFORT", "low")
    monkeypatch.setenv("LLM_BACKUP_MODEL", "second")
    up = Upstream(full="first")
    c = app(up, demo_model="first", demo_daily=1)
    assert demo(c, "reset").json()["from"] == "ai" and demo(c, "reset").json()["from"] == "memory"
    assert [(b["model"], b.get("reasoning_effort")) for b in up.calls] == [("first", "low"), ("second", None)]
    up.full = "second"
    monkeypatch.setenv("LLM_BACKUP_MODEL", "first")
    assert demo(app(up, demo_model="second"), "reset").status_code == 200 and len(up.calls) == 4


class Judge(Upstream):
    """An AI service that gives second opinions (max_tokens is tiny) and also answers questions."""

    def __init__(self, says):
        super().__init__()
        self.says, self.checks = says, []

    def client(self):
        answers = super().client()

        def handle(request):
            body = json.loads(request.content)
            if body["model"] != "judge":
                return answers.post("chat/completions", json=body)
            self.checks.append(body["messages"][-1]["content"])
            return httpx.Response(500 if self.says is None else 200, json={"choices": [{"message": {"content": self.says}}]})
        return httpx.Client(transport=httpx.MockTransport(handle), base_url="http://ai/v1/")


@pytest.fixture
def judging(monkeypatch):
    monkeypatch.setenv("CHECK_MODEL", "judge")
    monkeypatch.setitem(VECTORS, "regain", [0.9, 0.436, 0])          # 0.90 like "reset": alike, but not clearly the same


@pytest.mark.parametrize("says, how", [("YES", "checked"), (" yes.", "checked"), ("NO", "miss"), ("I think yes", "miss"), (None, "miss")])
def test_second_opinion_decides_when_questions_are_only_alike(judging, store, says, how):
    up = Judge(says)
    c = app(up, store)
    assert [ask(c, q).headers["x-cache"] for q in ("How do I reset it?", "I want to regain it")] == ["miss", how]
    assert len(up.checks) == 1 and len(up.calls) == (1 if how == "checked" else 2)
    assert c.get("/api/stats").json()["hit_rate"] == (0.5 if how == "checked" else 0)


def test_second_opinion_is_only_asked_when_needed(judging):
    up = Judge("YES")
    c = app(up)
    for q in ("Reset after 30 days?", "reset after 30 days", "What is the weather?", "Regain after 60 days?", "Never regain after 30 days?"):
        ask(c, q)
    assert not up.checks and len(up.calls) == 4       # exact, unrelated, another number, a "never": no opinion can change those
    pair = {"first": "reset it", "second": "regain it"}
    d = c.post("/api/compare", json=pair).json()
    assert d["checked"] is True and d["reuse"] is True and d["score"] == 0.9


def test_second_opinions_count_towards_the_daily_limit(judging):
    up = Judge("YES")
    c = app(up, demo_model="m", demo_daily=1)
    assert demo(c, "reset").json()["from"] == "ai"
    assert demo(c, "regain").status_code == 429 and not up.checks
    d = c.post("/api/compare", json={"first": "reset", "second": "regain"}).json()
    assert d["checked"] is None and d["reuse"] is False
