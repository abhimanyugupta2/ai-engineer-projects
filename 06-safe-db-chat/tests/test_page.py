"""What the page shows about the database: the map of the views, the explanation of a query, and its list of attacks."""
import json
import re
from pathlib import Path

import psycopg
import pytest
from fastapi.testclient import TestClient

from app.explain import explain
from app.guard import TABLES, Blocked, check
from app.main import create_app
from eval.attacks import ATTACKS
from eval.questions import QUESTIONS
from test_guard import ask, reader  # noqa: F401 (reader is a fixture)

PAGE = (Path(__file__).parents[1] / "app/static/index.html").read_text()
BOOK = json.loads(re.search(r'<script type="application/json" id="book">(.*?)</script>', PAGE, re.S)[1])
words = lambda sql: [p["says"] for p in explain(sql)["parts"]]


def test_map_shows_only_the_three_views(reader):
    c = TestClient(create_app(reader, per_minute=2))
    views = c.get("/api/map").json()["views"]
    assert {v["name"]: [x["name"] for x in v["columns"]] for v in views} == TABLES      # so no phone numbers, no staff notes
    assert [v["rows"] for v in views][:2] == [200, 500]
    assert [c.get("/api/map").status_code for _ in range(2)] == [200, 429]
    assert c.post("/api/sql", json={"sql": "SELECT 1"}).status_code == 200, "looking at the map must not use up tries"


def test_map_when_the_database_is_away(reader, monkeypatch):
    app = create_app(reader)

    def away(*_):
        raise psycopg.OperationalError("secret address")
    monkeypatch.setattr("app.main.run", away)
    r = TestClient(app).get("/api/map")
    assert r.status_code == 503 and "secret" not in r.text


def test_answers_come_with_an_explanation(reader):
    got = ask(reader, "SELECT product, sum(amount) FROM loans WHERE status = 'approved' GROUP BY product")
    assert got["money"] == [1] and len(got["rows"]) == 4
    assert [p["says"] for p in got["parts"]] == ["Show product, and the total of amount.", "Look in loans.",
                                                 "Keep only rows where status is approved.", "One result for each product."]


@pytest.mark.parametrize("question,sql", QUESTIONS)
def test_every_normal_query_gets_an_explanation(question, sql):
    assert len(words(sql)) >= 2


def test_explanation_keeps_the_meaning():
    assert words("SELECT id FROM loans WHERE status = 'pending' AND (amount > 5 OR product <> 'home')")[2] == \
        "Keep only rows where status is pending and (amount is more than 5 or product is not home)."
    assert "smaller query" in words("SELECT count(*) FROM (SELECT id FROM loans) t")[1]
    assert words("SELECT city FROM customers ORDER BY city DESC LIMIT 2")[2:] == ["Sort by city, highest first.", "Stop after 2."]
    assert "TO_CHAR" in words("SELECT to_char(due_on, 'YYYY') FROM payments")[0], "what has no words is shown as SQL"
    assert explain("not sql at all (") == {"parts": [], "money": []}


@pytest.mark.parametrize("sql,money", [
    ("SELECT count(amount), max(amount), id FROM loans", [1]), ("SELECT * FROM loans", []),
    ("SELECT sum(amount) / 100000 FROM loans", [0]), ("SELECT 100 * sum(amount) / sum(amount) FROM loans", []),
    ("WITH t AS (SELECT product, sum(amount) AS total FROM loans GROUP BY 1) SELECT product, total FROM t", [1])])
def test_which_columns_are_rupees(sql, money):
    assert explain(sql)["money"] == money


def test_the_attacks_on_the_page_are_the_tested_ones():
    assert [sql for _, group in BOOK["attacks"] for sql in group] == ATTACKS
    passes = []
    for sql in ATTACKS:
        try:
            check(sql)
            passes.append(sql)
        except Blocked:
            pass
    assert BOOK["second"] == passes and len(passes) == 3        # the page says lock 2 stops these


def test_the_tools_do_what_the_page_says(reader):
    c = TestClient(create_app(reader, per_minute=100))
    stopped = [c.post("/api/sql", json={"sql": t["sql"]}).json()["blocked"] for t in BOOK["tools"]]
    assert all(stopped[:7]) and stopped[7:] == [None, None]
