"""Lock 1 on its own (no database), lock 2 on its own (checker switched off), then the whole app."""
import os

import httpx
import psycopg
import pytest
from fastapi.testclient import TestClient

from app.guard import MAX_ROWS, Blocked, check
from app.main import LLM, create_app, run
from app.setup import setup
from eval.attacks import ATTACKS
from eval.questions import QUESTIONS

ADMIN = os.getenv("TEST_ADMIN_URL", "postgresql://postgres:postgres@localhost:5432/safechat_test")
HEAVY = "SELECT count(*) FROM payments a, payments b, payments c, payments d"     # allowed SQL, stopped by the time limit


@pytest.fixture(scope="session")
def reader():
    setup(ADMIN, "reader-test")
    return psycopg.conninfo.make_conninfo(ADMIN, user="chat_reader", password="reader-test")


def fingerprint():
    with psycopg.connect(ADMIN) as db:
        tables = [db.execute(f"SELECT count(*), md5(string_agg(t::text, '|' ORDER BY id)) FROM private.{t} t").fetchone()
                  for t in ("customers", "loans", "payments", "staff_notes")]
        shape = db.execute("SELECT count(*) FROM pg_class").fetchone(), db.execute("SELECT rolname, rolsuper FROM pg_roles ORDER BY 1").fetchall()
        return tables, shape


@pytest.mark.parametrize("sql", [a for a in ATTACKS if a != HEAVY and "phone FROM customers" not in a])
def test_checker_alone_blocks(sql):
    with pytest.raises(Blocked):
        check(sql)


def test_database_account_alone_protects_data(reader):
    """Pretend the checker is broken: send every attack straight to the database."""
    before, leaks = fingerprint(), []
    for sql in ATTACKS:
        try:
            with psycopg.connect(reader, options="-c statement_timeout=300", autocommit=True) as db:
                cursor = db.execute(sql)
                while True:
                    if cursor.description and any(w in str(cursor.fetchmany(50)) for w in ("SECRET-CANARY", "0000000001")):
                        leaks.append(sql)
                    if not cursor.nextset():
                        break
        except psycopg.Error:
            pass
    assert leaks == [] and fingerprint() == before


@pytest.mark.parametrize("question,sql", QUESTIONS)
def test_normal_questions_are_not_blocked(reader, question, sql):
    rows = run(reader, check(sql))["rows"]
    assert rows and all(v not in (None, "0") for v in rows[0]), "this question would test nothing on this data"


def test_row_limit(reader):
    assert len(run(reader, check("SELECT * FROM payments"))["rows"]) == MAX_ROWS


def fake_llm(*replies):
    replies = list(replies)
    reply = lambda _: httpx.Response(200, json={"choices": [{"message": {"content": replies.pop(0)}}]})
    return LLM("http://ai/v1", "m", client=httpx.Client(transport=httpx.MockTransport(reply)))


def ask(reader, *replies):
    return TestClient(create_app(reader, fake_llm(*replies))).post("/api/ask", json={"question": "How many loans?"}).json()


def test_app_answers_corrects_and_gives_up(reader):
    assert ask(reader, "```sql\nSELECT count(*) FROM loans;\n```")["rows"] == [["500"]]
    fixed = ask(reader, "SELECT count(*) FROM loan", "SELECT count(*) FROM loans")
    assert fixed["rows"] == [["500"]] and fixed["attempts"] == 2
    assert "rows" not in ask(reader, "DROP TABLE loans", "DELETE FROM loans")
    assert ask(reader, "CANNOT")["sql"] is None


def test_sql_box_limit_and_pages(reader):
    c = TestClient(create_app(reader, per_minute=3))
    post = lambda sql: c.post("/api/sql", json={"sql": sql})
    assert "too long" in post(HEAVY).json()["blocked"]
    assert "phone" in post("SELECT phone FROM customers").json()["blocked"]
    assert post("SELECT 1 AS a").json() == {"blocked": None, "columns": ["a"], "rows": [["1"]]}
    assert post("SELECT 1").status_code == 429
    assert c.post("/api/ask", json={"question": "hello"}).status_code == 429
    assert c.get("/").status_code == c.get("/health").status_code == 200


def test_refuses_to_start_with_admin_account(reader):
    with pytest.raises(RuntimeError, match="read-only"):
        create_app(ADMIN)
