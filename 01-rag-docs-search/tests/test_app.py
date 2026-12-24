"""Fast tests with stand-in models, so they need no downloads, keys or internet."""
import json
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.answer import LLM, NOT_FOUND, LLMError, check_citations
from app.ingest import MAX_CHARS, Passage, clean, split_long, split_page
from app.library import section
from app.main import Limiter, create_app
from app.search import BM25, SearchEngine, fuse, words
from eval.questions import ANSWERABLE, UNANSWERABLE

PAGE = """---
title: "Time off"
---
Intro text that is long enough to be kept as a passage here.

## Holiday
You can take 25 days of holiday. See [the form](https://example.com/form).

### Carry over
Up to five unused days move into the next year.

```bash
# not a heading
```
## Sick time
Call your manager before nine in the morning if you are ill.
"""


def fake_embed(texts):
    out = np.zeros((len(texts), 64))
    for row, text in enumerate(texts):
        for w in words(text):
            out[row, sum(map(ord, w)) % 64] += 1
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


def fake_rerank(query, texts):
    return [len(set(words(query)) & set(words(t))) - 1.0 for t in texts]


@pytest.fixture
def engine():
    return SearchEngine(split_page("hr/time-off.md", PAGE), fake_embed, fake_rerank)


def fake_llm(reply=None, status=200):
    def respond(request):
        return httpx.Response(status, json={"choices": [{"message": {"content": reply}}]})
    return LLM("http://llm/v1", "fake", "secret-key", httpx.Client(transport=httpx.MockTransport(respond)))


def client(engine, llm=None, **options):
    return TestClient(create_app(engine, llm, min_score=0, **{"limiter": Limiter(100, 100), **options}))


def test_passages_keep_headings_and_links():
    parts = split_page("hr/time-off.md", PAGE)
    assert [p.heading for p in parts] == ["", "Holiday", "Holiday > Carry over", "Sick time"]
    assert parts[1].url == "https://handbook.gitlab.com/handbook/hr/time-off/#holiday"
    assert "the form" in parts[1].text and "example.com" not in parts[1].text
    assert "# not a heading" in parts[2].text


def test_index_page_url():
    assert split_page("finance/_index.md", PAGE)[0].url == "https://handbook.gitlab.com/handbook/finance/"


def test_shortcodes_removed_but_content_kept():
    assert clean('{{% alert title="x" %}}Keep me{{% /alert %}}') == "Keep me"


def test_long_text_is_split_without_losing_anything():
    text = " ".join(f"Sentence number {i}." for i in range(400)) + "\n" + "x" * 3000
    parts = split_long(text)
    assert max(map(len, parts)) <= MAX_CHARS
    assert "".join("".join(parts).split()) == "".join(text.split())


def test_bm25_prefers_rare_word():
    scores = BM25(["leave policy", "leave policy jury", "leave"]).scores("jury leave")
    assert scores.argmax() == 1


def test_fusion_rewards_agreement():
    assert fuse([[1, 2, 3], [2, 4, 1]])[0] == 2


@pytest.mark.parametrize("mode", ["bm25", "embeddings", "hybrid", "rerank"])
def test_every_mode_finds_the_passage(engine, mode):
    assert engine.search("unused days next year", mode=mode)[0][0].heading == "Holiday > Carry over"


def test_vectors_are_cached_until_text_changes(tmp_path):
    calls = []

    def counting(texts):
        calls.append(len(texts))
        return fake_embed(texts)

    parts, cache = split_page("a.md", PAGE), tmp_path / "index.npz"
    SearchEngine(parts, counting, fake_rerank, cache)
    SearchEngine(parts, counting, fake_rerank, cache)
    assert calls == [4]
    SearchEngine(parts[:2], counting, fake_rerank, cache)
    assert calls == [4, 2]


def test_citations_checked():
    two = [Passage("p", "Leave", "Holiday", "u", "Staff may take 25 days of holiday each year."),
           Passage("p", "Travel", "Hotels", "u", "A hotel room may cost up to $300 per night.")]
    assert check_citations("25 days [1, 9]. Ask first [2].", two) == ("25 days [1]. Ask first [2].", [1, 2])
    assert check_citations("40 days [7].", two) == (NOT_FOUND, [])
    # A forgotten source is added only if a passage really backs the answer.
    assert check_citations("A hotel room may cost up to $300.", two) == ("A hotel room may cost up to $300. [2]", [2])
    assert check_citations("A hotel room may cost up to $400.", two) == (NOT_FOUND, [])
    assert check_citations("Bananas contain potassium.", two) == (NOT_FOUND, [])
    # Other ways that models write the same reference.
    for typed in ("25 days【1】.", "25 days [1†source].", "25\u202fdays 【1†L3-L5】."):
        assert check_citations(typed, two)[1] == [1]
    assert check_citations("I couldn\u2019t find that in the handbook.", two) == (NOT_FOUND, [])


def test_ask_returns_cited_answer(engine):
    data = client(engine, fake_llm("You get 25 days [1].")).post(
        "/api/ask", json={"question": "holiday days"}).json()
    assert data["answer"] == "You get 25 days [1]."
    assert [s["n"] for s in data["sources"] if s["used"]] == [1]


def test_off_topic_never_reaches_llm(engine):
    class Forbidden:
        model = "x"

        def write(self, *_):
            raise AssertionError("LLM should not be called")

    data = client(engine, Forbidden()).post("/api/ask", json={"question": "volcano pizza"}).json()
    assert data["answer"] == NOT_FOUND and data["sources"] == []


def test_llm_failure_falls_back_to_passages_and_hides_key(engine, caplog):
    llm = fake_llm(status=500)
    with pytest.raises(LLMError) as error:
        llm.write("q", engine.passages)
    data = client(engine, llm).post("/api/ask", json={"question": "holiday days"}).json()
    assert data["answer"] is None and data["sources"] and "not responding" in data["note"]
    assert "secret-key" not in str(error.value) + caplog.text + json.dumps(data)


def test_limits(engine):
    c = client(engine, fake_llm("Yes [1]."), limiter=Limiter(2, 1))
    ask = lambda: c.post("/api/ask", json={"question": "holiday days"})
    assert ask().json()["answer"] == "Yes [1]."
    assert "limit" in ask().json()["note"]        # daily LLM allowance used up
    assert ask().status_code == 429               # too many from one visitor


def test_bad_input_health_and_home(engine):
    c = client(engine)
    assert c.post("/api/ask", json={"question": "x" * 501}).status_code == 422
    assert c.get("/health").json() == {"status": "ok", "passages": 4, "llm": None, "proxies": 0}
    assert "company handbook" in c.get("/").text


def test_neighbours_stay_inside_the_section():
    page = "## A\n" + "\n".join("a" * 700 + str(i) for i in range(3)) + "\n## B\n" + "b" * 100
    parts = split_page("x.md", page)
    found = SearchEngine(parts, fake_embed, fake_rerank).with_neighbours(parts[2])
    assert "a1" in found.text and "a2" in found.text and "a0" not in found.text and "b" not in found.text


def test_thinking_models_get_room_to_think(monkeypatch):
    sent = []

    def server(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    llm = LLM("http://x/v1", "m", client=httpx.Client(transport=httpx.MockTransport(server)))
    llm.write("q", [])
    monkeypatch.setenv("LLM_REASONING_EFFORT", "low")
    llm.write("q", [])
    assert "reasoning_effort" not in sent[0] and sent[0]["max_tokens"] == 600
    assert sent[1]["reasoning_effort"] == "low" and sent[1]["max_tokens"] == 2000


def test_question_is_also_searched_in_policy_words(engine):
    asked = []

    class Model:
        model = "x"

        def reword(self, question):
            asked.append(question)
            return "holiday entitlement"

        def write(self, question, passages):
            return "You get 25 days [1]."

    assert client(engine, Model(), reword=False).post("/api/ask", json={"question": "holiday days"}).json()["searched_for"] == ""
    assert not asked
    data = client(engine, Model(), reword=True).post("/api/ask", json={"question": "holiday days", "write": False}).json()
    assert asked == ["holiday days"] and data["searched_for"] == "holiday entitlement"
    assert data["answer"] is None and data["sources"]

    class Broken(Model):
        def reword(self, question):
            raise LLMError("x")

    assert client(engine, Broken(), reword=True).post("/api/ask", json={"question": "holiday days"}).json()["answer"]


def test_each_visitor_has_their_own_limit_behind_proxies(engine, monkeypatch):
    monkeypatch.setenv("TRUST_PROXY", "3")
    c = client(engine, limiter=Limiter(1, 100))

    def ask(header):
        return c.post("/api/ask", json={"question": "holiday"}, headers={"x-forwarded-for": header}).status_code

    assert ask("1.1.1.1, 10.0.0.1, 10.0.0.2") == 200
    assert ask("2.2.2.2, 10.0.0.1, 10.0.0.2") == 200
    assert ask("9.9.9.9, 1.1.1.1, 10.0.0.3, 10.0.0.2") == 429       # a made-up address in front changes nothing


def test_backup_model_takes_over_at_the_limit(monkeypatch):
    monkeypatch.setenv("LLM_BACKUP_MODEL", "second")
    monkeypatch.setenv("LLM_REASONING_EFFORT", "low")
    asked = []

    def respond(request):
        body = json.loads(request.content)
        asked.append((body["model"], body.get("reasoning_effort")))
        return httpx.Response(429 if body["model"] == "first" else 200, json={"choices": [{"message": {"content": "hello"}}]})

    llm = LLM("http://llm/v1", "first", "", httpx.Client(transport=httpx.MockTransport(respond)))
    assert llm.reword("hi") == "hello" and asked == [("first", "low"), ("second", None)]


def test_remarks_are_not_searched():
    for remark in ("This question is outside the scope of company policy.", "I cannot answer this question"):
        assert fake_llm(remark).reword("Who won the world cup?") == ""
    assert fake_llm('"Paid parental leave allowance."').reword("We had a baby") == "Paid parental leave allowance"


def test_every_page_is_a_book(engine):
    c = client(engine)
    assert c.get("/api/books").json() == {"books": [{"id": 0, "title": "Time off", "section": "Hr", "passages": 4}]}
    book = c.get("/api/books/0").json()
    assert book["url"] == "https://handbook.gitlab.com/handbook/hr/time-off/"
    assert [p["heading"] for p in book["pages"]] == ["", "Holiday", "Holiday > Carry over", "Sick time"]
    found = c.post("/api/ask", json={"question": "holiday days", "write": False}).json()["sources"][0]
    assert (found["book"], book["pages"][found["page"]]["heading"]) == (0, found["heading"])      # opens at the right page


def test_book_ids_are_only_places_in_a_list(engine):
    c = client(engine)
    assert [c.get(f"/api/books/{i}").status_code for i in (1, -1, 10**30)] == [404] * 3
    assert c.get("/api/books/hr").status_code == 422
    assert c.get("/api/books/..%2F..%2FREADME.md").status_code in (404, 422)


def test_books_that_share_words(engine):
    two = SearchEngine(engine.passages + split_page("hr/pay.md", "Salaries are paid on the last working day of the month."),
                       fake_embed, fake_rerank)
    c = client(two)
    assert c.get("/api/words", params={"q": "salaries this month"}).json() == {"books": [1]}
    assert c.get("/api/words", params={"q": "volcano pizza"}).json() == {"books": []}
    assert c.get("/api/words", params={"q": "x" * 501}).status_code == 422


def test_reading_has_its_own_limit(engine):
    c = client(engine, limiter=Limiter(1, 1), reading=Limiter(2, 0))
    assert [c.get("/api/books/0").status_code for _ in range(3)] == [200, 200, 429]
    assert c.post("/api/ask", json={"question": "holiday days"}).status_code == 200


def test_shelf_names():
    assert [section(p) for p in ("finance/expenses.md", "finance/tax/_index.md", "people-group/visas.md",
                                 "people-group/pronouns.md", "other-team/x.md")] == [
        "Travel and expenses", "Accounts and planning", "Joining and leaving", "Conduct and respect", "Other team"]


def test_results_on_the_page_match_the_eval_files(engine):
    """The page shows every test question with its real result, so the two must not drift apart."""
    page = client(engine).get("/").text.replace("\\'", "'")
    root = Path(__file__).parent.parent / "eval"
    cases = json.loads((root / "answers.json").read_text())["cases"]
    for case in cases[:len(ANSWERABLE)]:
        assert ("+" if case["right"] else "-") + case["question"] in page
    assert all(q in page for q in UNANSWERABLE)
    for mode, found in json.loads((root / "results.json").read_text())["modes"].items():
        assert f"{found['all']['recall@1']:.0%}"[:-1] + "," + f"{found['all']['recall@5']:.0%}"[:-1] in page, mode
