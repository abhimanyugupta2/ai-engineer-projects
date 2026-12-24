"""The start step, as on a free cloud database: the owner is not a superuser. Then the messages when the AI can't answer."""
import json
import os
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import quote

import httpx
import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from app.main import LLM, create_app
from app.reader import TooStrong, check_reader
from app.setup import DATA, setup
from app.start import Stop, prepare, reader_url

ADMIN = os.getenv("TEST_ADMIN_URL", "postgresql://postgres:postgres@localhost:5432/safechat_test")
OWNER_PASSWORD, READER_PASSWORD = "0wner p@ss/w:rd?#&%41", "re@der/p:ss %41+é"     # hard to put in an address, on purpose
SECRETS = [form(p) for p in (OWNER_PASSWORD, READER_PASSWORD) for form in (str, lambda p: quote(p, safe=""))]


def server(*commands):
    with psycopg.connect(ADMIN, autocommit=True) as db:
        for command in commands:
            db.execute(command)


@pytest.fixture(scope="module")
def spare_role():
    """Accounts are shared by all databases on a server, so put the other tests' chat_reader aside for a moment."""
    with psycopg.connect(ADMIN) as db:
        there = db.execute("SELECT FROM pg_roles WHERE rolname = 'chat_reader'").fetchone() is not None
    if there:
        server("ALTER ROLE chat_reader RENAME TO chat_reader_aside")
    yield
    if there:
        server("ALTER ROLE chat_reader_aside RENAME TO chat_reader")


@pytest.fixture
def owner(spare_role):
    """The address of an empty database and its owner: no superuser, but may create accounts."""
    clean = ("DROP DATABASE IF EXISTS start_test WITH (FORCE)", "DROP ROLE IF EXISTS chat_reader", "DROP ROLE IF EXISTS start_owner")
    server(*clean, f"CREATE ROLE start_owner LOGIN CREATEROLE CREATEDB NOSUPERUSER PASSWORD '{OWNER_PASSWORD}'",
           "CREATE DATABASE start_test OWNER start_owner")
    at = conninfo_to_dict(ADMIN)
    yield f"postgresql://start_owner:{quote(OWNER_PASSWORD, safe='')}@{at['host']}:{at.get('port', 5432)}/start_test?sslmode=prefer"
    server(*clean)


def settings(owner, **more):
    return {"ADMIN_DATABASE_URL": owner, "READER_PASSWORD": READER_PASSWORD, "DB_WAIT_SECONDS": "5", **more}


def one(url, query):
    with psycopg.connect(url) as db:
        return db.execute(query).fetchone()[0]


def by_hand(url, *commands):
    with psycopg.connect(url) as db:
        for command in commands:
            db.execute(command)


def launch(env):
    """Run the real start command. Returns it and its web address."""
    for port in range(9600, 9700):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)):
                break
    clean = {k: v for k, v in os.environ.items() if k not in ("DATABASE_URL", "ADMIN_DATABASE_URL", "READER_PASSWORD") and not k.startswith("LLM_")}
    process = subprocess.Popen([sys.executable, "-m", "app.start"], env={**clean, "PORT": str(port), **env}, text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return process, f"http://127.0.0.1:{port}"


def until_ready(process, web):
    for _ in range(100):
        try:
            return httpx.get(f"{web}/health").json()
        except httpx.TransportError:
            assert process.poll() is None, process.stdout.read()
            time.sleep(0.2)
    raise AssertionError("the web server did not start")


def output(process):
    process.terminate()
    return process.communicate(timeout=10)[0]


def test_empty_database_to_working_app_and_a_second_start(owner):
    made = []
    for expected in ("made the demo data", "already set up"):
        process, web = launch(settings(owner))
        try:
            until_ready(process, web)
            sql = lambda text: httpx.post(f"{web}/api/sql", json={"sql": text}).json()
            assert sql("SELECT count(*) FROM loans")["rows"] == [["500"]]
            assert "Only questions" in sql("DROP TABLE loans")["blocked"]
            # Linux shows what the web process really holds.
            held = open(f"/proc/{process.pid}/environ", "rb").read().decode()
            command = open(f"/proc/{process.pid}/cmdline").read()
            assert "uvicorn" in command and "DATABASE_URL=postgresql://chat_reader:" in held
            for secret in ("ADMIN_DATABASE_URL", "READER_PASSWORD", "start_owner", *SECRETS[:2]):
                assert secret not in held and secret not in command
        finally:
            text = output(process)
        assert expected in text and not any(s in text for s in (*SECRETS, "postgresql://"))
        made.append(one(owner, "SELECT 'private.loans'::regclass::oid"))
    assert made[0] == made[1], "the second start must not make the data again"


def test_address_only_still_works_and_the_owner_is_refused(owner):
    reader = prepare(settings(owner))["DATABASE_URL"]
    process, web = launch({"DATABASE_URL": reader})
    try:
        assert until_ready(process, web)["status"] == "ok"
    finally:
        output(process)
    process, _ = launch({"DATABASE_URL": owner})
    text = process.communicate(timeout=20)[0]
    assert process.returncode == 1 and "read-only account" in text and not any(s in text for s in SECRETS)


@pytest.mark.parametrize("damage", [
    "DROP TABLE private.payments CASCADE", "DELETE FROM private.staff_notes", "DROP VIEW chat.loans", "DROP SCHEMA chat CASCADE",
    DATA[:DATA.index("INSERT INTO private.loans")]])
def test_half_finished_setup_is_repaired(owner, damage):
    prepare(settings(owner))
    by_hand(owner, damage)
    reader = prepare(settings(owner))["DATABASE_URL"]
    assert [one(reader, f"SELECT count(*) FROM chat.{t}") > 0 for t in ("customers", "loans", "payments")] == [True] * 3
    assert one(owner, "SELECT count(*) FROM private.staff_notes") == 1


def test_lost_rights_and_new_password_are_repaired_without_new_data(owner):
    prepare(settings(owner))
    before = one(owner, "SELECT 'private.loans'::regclass::oid")
    by_hand(owner, "REVOKE ALL ON chat.loans FROM chat_reader")
    reader = prepare(settings(owner, READER_PASSWORD="another one"))["DATABASE_URL"]
    assert one(reader, "SELECT count(*) FROM chat.loans") == 500
    assert one(owner, "SELECT 'private.loans'::regclass::oid") == before


def test_many_starts_at_once(owner):
    env = prepare(settings(owner))      # first a finished one, then five at once on an empty database
    by_hand(owner, "DROP SCHEMA chat CASCADE", "DROP SCHEMA private CASCADE", "REVOKE ALL ON DATABASE start_test FROM chat_reader",
            "DROP ROLE chat_reader")
    with ThreadPoolExecutor(5) as pool:
        assert sorted(pool.map(lambda _: setup(owner, READER_PASSWORD, keep=True), range(5))) == [False] * 4 + [True]
    check_reader(env["DATABASE_URL"])


def test_owner_who_may_not_create_accounts(owner):
    server("ALTER ROLE start_owner NOCREATEROLE")
    process, _ = launch(settings(owner))
    text = process.communicate(timeout=20)[0]
    assert process.returncode == 1 and "not allowed to prepare the database" in text and "never runs with the owner's account" in text
    assert "Traceback" not in text and not any(s in text for s in SECRETS)
    assert one(owner, "SELECT count(*) FROM pg_namespace WHERE nspname IN ('chat', 'private')") == 0, "nothing may be left behind"


def test_account_that_does_not_own_the_database(owner):
    server("ALTER DATABASE start_test OWNER TO postgres", "GRANT CREATE ON DATABASE start_test TO start_owner")
    check_reader(prepare(settings(owner))["DATABASE_URL"])
    prepare(settings(owner))


def test_never_deletes_what_it_did_not_make(owner):
    by_hand(owner, "CREATE SCHEMA private", "CREATE TABLE private.customers AS SELECT 'a real customer' AS name")
    with pytest.raises(Stop, match="didn't make"):
        prepare(settings(owner))
    assert one(owner, "SELECT name FROM private.customers") == "a real customer"


@pytest.mark.parametrize("too_much,power", [
    ("ALTER ROLE chat_reader CREATEDB", "manage the server"),
    ("GRANT pg_write_all_data TO chat_reader", "act as another account"),
    ("GRANT pg_read_all_data TO chat_reader", "act as another account"),
    ("CREATE TABLE public.mine(); ALTER TABLE public.mine OWNER TO chat_reader", "control things it owns"),
    ("GRANT CREATE ON SCHEMA chat TO chat_reader", "create tables"),
    ("GRANT DELETE ON chat.loans TO chat_reader", "change data"),
    ("GRANT UPDATE (amount) ON private.loans TO PUBLIC", "change data"),
    ("GRANT USAGE ON SCHEMA private TO chat_reader; GRANT SELECT (phone) ON private.customers TO chat_reader", "read hidden data"),
    ("GRANT USAGE ON SCHEMA private TO PUBLIC; GRANT SELECT ON private.staff_notes TO PUBLIC", "read hidden data"),
    ("DROP VIEW chat.customers; CREATE VIEW chat.customers AS SELECT * FROM private.customers; ALTER VIEW chat.customers OWNER TO start_owner",
     "read phone numbers")])
def test_refuses_a_reader_with_too_much_power(owner, too_much, power):
    prepare(settings(owner))
    by_hand(make_conninfo(ADMIN, dbname="start_test"), too_much)
    with pytest.raises(TooStrong, match=power):
        prepare(settings(owner))
    process, _ = launch(settings(owner))        # the real command stops too
    text = process.communicate(timeout=20)[0]
    assert process.returncode == 1 and power in text and "Traceback" not in text


@pytest.mark.parametrize("address", [
    "postgresql://o:x@db/shop", "postgres://o:x@db.example.com:6543/my%20shop?sslmode=require&application_name=a%26b",
    "postgresql://o:x@[::1]:5433/shop", "postgresql://o:x@a,b:1,2/shop?target_session_attrs=read-write",
    "postgresql://%2Fvar%2Frun/shop?user=o&password=x", "host=db user=o password=x dbname=shop"])
def test_reader_address_keeps_everything_else(address):
    made = reader_url(address, READER_PASSWORD)
    assert made.startswith("postgresql://chat_reader:")
    assert conninfo_to_dict(made) == conninfo_to_dict(address) | {"user": "chat_reader", "password": READER_PASSWORD}


def test_waits_for_a_late_database(owner):
    server("ALTER DATABASE start_test RENAME TO start_test_late")
    later = threading.Timer(2, server, ["ALTER DATABASE start_test_late RENAME TO start_test"])
    later.start()
    try:
        check_reader(prepare(settings(owner, DB_WAIT_SECONDS="20"))["DATABASE_URL"])
    finally:
        later.join()


@pytest.mark.parametrize("change,reason", [
    ({"ADMIN_DATABASE_URL": f"postgresql://o:{quote(OWNER_PASSWORD, safe='')}@localhost:9/x"}, "no connection"),
    ({"ADMIN_DATABASE_URL": make_conninfo(ADMIN, password=OWNER_PASSWORD)}, "wrong user name or password"),
    ({"ADMIN_DATABASE_URL": f"postgresql//o:{quote(OWNER_PASSWORD, safe='')}@localhost/x"}, "not written correctly"),
    ({"READER_PASSWORD": ""}, "Set READER_PASSWORD"), ({"READER_PASSWORD": OWNER_PASSWORD}, "must not be the owner's"),
    ({"ADMIN_DATABASE_URL": "", "DATABASE_URL": ""}, "Set ADMIN_DATABASE_URL")])
def test_stops_with_a_clear_reason_and_no_secrets(change, reason):
    start = time.monotonic()
    process, _ = launch(settings(f"postgresql://o:{quote(OWNER_PASSWORD, safe='')}@localhost:9/x", **{"DB_WAIT_SECONDS": "1", **change}))
    text = process.communicate(timeout=20)[0]
    assert process.returncode == 1 and reason in text and time.monotonic() - start < 15
    assert "Traceback" not in text and not any(s in text for s in SECRETS)


# ---- When the AI can't answer ----

@pytest.fixture
def ai():
    """A pretend AI service. Set ai.reply to (status, body)."""
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            status, body = service.reply
            self.send_response(status)
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def log_message(self, *_):
            pass
    service = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=service.serve_forever, daemon=True).start()
    yield service
    service.shutdown()


@pytest.mark.parametrize("reply,words", [
    ((429, {"error": {"message": "Rate limit reached for org_123"}}), "The free AI limit was reached. Please try again in a minute."),
    ((401, {"error": {"message": "bad key"}}), "The AI is not answering right now."),
    ((200, {"choices": []}), "The AI is not answering right now."), (None, "No AI is connected")])
def test_plain_words_when_the_ai_cannot_answer(owner, ai, reply, words):
    ai.reply = reply
    app = create_app(prepare(settings(owner))["DATABASE_URL"], LLM(f"http://127.0.0.1:{ai.server_port}/v1", "m") if reply else None)
    r = TestClient(app).post("/api/ask", json={"question": "How many loans?"})
    assert r.status_code == 503 and r.json()["detail"].startswith(words)
    assert TestClient(app).post("/api/sql", json={"sql": "SELECT count(*) FROM loans"}).json()["rows"] == [["500"]]


@pytest.mark.parametrize("proxies,way", [("1", "9.9.9.{n}, {visitor}"), ("3", "9.9.9.{n}, {visitor}, 6.6.6.6, 10.0.0.{n}")])
def test_limit_is_per_visitor_behind_proxies(owner, monkeypatch, proxies, way):
    monkeypatch.setenv("TRUST_PROXY", proxies)
    client = TestClient(create_app(prepare(settings(owner))["DATABASE_URL"], per_minute=2))
    ask = lambda n, visitor: client.post("/api/sql", json={"sql": "SELECT 1"}, headers={"X-Forwarded-For": way.format(n=n, visitor=visitor)}).status_code
    assert [ask(n, "5.5.5.5") for n in range(3)] == [200, 200, 429], "a visitor can't escape by faking the start of the list"
    assert ask(4, "7.7.7.7") == 200
