"""Tests with stand-ins for the AI service, the embedding model and Redis. No network needed."""
import json
import threading
import time

import fakeredis
import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.cache import MemoryStore, RedisStore, same_details
from app.main import create_app

VECTORS = {"reset": [1, 0, 0], "change": [0.98, 0.2, 0], "weather": [0, 0, 1]}


def embed(texts):
    v = np.array([next((v for word, v in VECTORS.items() if word in t.lower()), [0, 1, 0]) for t in texts], np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


class Upstream:
    def __init__(self, status=200, finish="stop", wait=0):
        self.calls, self.status, self.finish, self.wait = [], status, finish, wait

    def client(self):
        def handle(request):
            self.calls.append(json.loads(request.content))
            time.sleep(self.wait)
            if self.status != 200:
                return httpx.Response(self.status, json={"error": "busy"})
            return httpx.Response(200, json={"choices": [{"message": {"content": f"answer {len(self.calls)}"}, "finish_reason": self.finish}],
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
    ("Why doesn’t it work", "why doesn't it work", True), ("Pay 1,000 now", "pay now 1,000", True)])
def test_details(a, b, same):
    assert same_details(a, b) is same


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
