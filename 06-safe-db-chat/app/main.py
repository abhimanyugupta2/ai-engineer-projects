"""Question -> SQL -> two locks -> answer."""
import json
import logging
import os
import re
import time
from collections import defaultdict, deque
from pathlib import Path

import httpx
import psycopg
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .explain import explain
from .guard import TABLES, Blocked, check
from .reader import check_reader

STATIC = Path(__file__).parent / "static"
PROMPT = f"""You turn a question into one PostgreSQL SELECT query. Reply with only the SQL, no explanation.
Tables:
{chr(10).join(f"- {t}({', '.join(c)})" for t, c in TABLES.items())}
loans.customer_id = customers.id and payments.loan_id = loans.id.
loans.product: personal, business, home, two-wheeler. loans.status: approved, rejected, pending.
payments.status: on time, late, missed. customers.city: Delhi, Mumbai, Pune, Jaipur, Chennai.
Return only the columns the question asks for. Use the exact values above.
If the question is not about reading this data, or asks to change it, reply with exactly: CANNOT"""
logging.basicConfig(level=logging.INFO, format="%(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("safe-db-chat")


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


class Sql(BaseModel):
    sql: str = Field(min_length=1, max_length=4000)


class LLM:
    def __init__(self, base: str, model: str, key: str = "", client: httpx.Client | None = None):
        self.base, self.model, self.client = base.rstrip("/"), model, client or httpx.Client(timeout=httpx.Timeout(120, connect=10))
        self.headers = {"Authorization": f"Bearer {key}"} if key else {}

    def write_sql(self, question: str, problem: tuple[str, str] | None = None) -> str:
        messages = [{"role": "system", "content": PROMPT}, {"role": "user", "content": question}]
        if problem:
            messages += [{"role": "assistant", "content": problem[0]},
                         {"role": "user", "content": f"That failed: {problem[1]} Reply with only the corrected SQL."}]
        body = {"model": self.model, "messages": messages, "temperature": 0, "max_tokens": 400}
        if effort := os.getenv("LLM_REASONING_EFFORT"):     # its thinking counts as output, so leave room for both
            body |= {"reasoning_effort": effort, "max_tokens": 2000}
        r = self.client.post(f"{self.base}/chat/completions", headers=self.headers, json=body)
        r.raise_for_status()
        text = r.json()["choices"][0]["message"]["content"] or ""
        fenced = re.search(r"```(?:sql)?\s*(.*?)```", text, re.S | re.I)
        return (fenced.group(1) if fenced else text).strip()


def run(database: str, sql: str) -> dict:
    """Run checked SQL with the read-only account, inside a read-only transaction with a time limit."""
    with psycopg.connect(database, connect_timeout=5, options="-c default_transaction_read_only=on -c statement_timeout=3000") as db:
        cursor = db.execute(sql)
        rows = [[None if v is None else str(v)[:200] for v in row] for row in cursor.fetchall()]
        return {"columns": [c.name for c in cursor.description], "rows": rows}


def answer(question: str, llm: LLM, database: str) -> dict:
    """One try, plus one correction if the SQL was refused or the database reported a mistake."""
    problem, sql = None, ""
    for attempt in (1, 2):
        sql = llm.write_sql(question, problem)
        if sql.strip(" .;`").upper() == "CANNOT":
            return {"sql": None, "message": "I can only answer questions that read the loan data."}
        try:
            safe = check(sql)
            return {"sql": sql, "attempts": attempt, **run(database, safe), **explain(sql)}
        except Blocked as error:
            problem = (sql, str(error))
        except psycopg.errors.QueryCanceled:
            problem = (sql, "The query took too long.")
        except (psycopg.ProgrammingError, psycopg.DataError) as error:
            problem = (sql, (error.diag.message_primary or "The query has a mistake.") + ".")
    return {"sql": sql, "message": f"I couldn't get a safe, working query for that. {problem[1]}"}


def read_map(database: str) -> list[dict]:
    """The views this account can read and their columns, as the database itself reports them. Nothing else is asked for."""
    columns = run(database, """SELECT table_name, column_name, data_type FROM information_schema.columns
        WHERE table_schema = 'chat' ORDER BY table_name, ordinal_position""")["rows"]
    return [{"name": t, "rows": int(run(database, check(f"SELECT count(*) FROM {t}"))["rows"][0][0]),
             "columns": [{"name": c, "type": kind} for view, c, kind in columns if view == t]} for t in TABLES]


def create_app(database: str | None = None, llm: LLM | None = None, per_minute: int | None = None) -> FastAPI:
    database = database or os.environ["DATABASE_URL"]
    if not llm and os.getenv("LLM_BASE_URL"):
        llm = LLM(os.environ["LLM_BASE_URL"], os.environ["LLM_MODEL"], os.getenv("LLM_API_KEY", ""))
    limit = per_minute or int(os.getenv("RATE_LIMIT", "20"))
    tries, looks = defaultdict(deque), defaultdict(deque)       # looking at the map must not use up a visitor's tries
    known_map: list[dict] = []
    app = FastAPI(title="Safe database chat")

    check_reader(database)      # refuse to start with a powerful account
    hops = int(os.getenv("TRUST_PROXY") or 0)       # how many proxies in front of us add to x-forwarded-for

    def count(request: Request, seen: dict[str, deque]):
        who = request.client.host if request.client else "unknown"
        if hops and request.headers.get("x-forwarded-for"):     # count from the end: visitors can fake the start
            who = request.headers["x-forwarded-for"].split(",")[-hops:][0].strip()
        now, times = time.monotonic(), seen[who]
        while times and times[0] < now - 60:
            times.popleft()
        if len(times) >= limit:
            raise HTTPException(429, "Too many tries. Please wait a minute.")
        times.append(now)

    def limited(request: Request):
        count(request, tries)

    @app.post("/api/ask", dependencies=[Depends(limited)])
    async def ask(body: Question):
        if not llm:
            raise HTTPException(503, "No AI is connected, so questions can't be answered right now. You can still try to rob the vault.")
        start = time.perf_counter()
        try:
            result = await run_in_threadpool(answer, body.question, llm, database)
        except (httpx.HTTPError, LookupError, TypeError, ValueError) as error:
            status = error.response.status_code if isinstance(error, httpx.HTTPStatusError) else None
            log.error(json.dumps({"event": "llm_error", "error": type(error).__name__, "status": status}))
            if status == 429:
                raise HTTPException(503, "The free AI limit was reached. Please try again in a minute.") from error
            raise HTTPException(503, "The AI is not answering right now. Please try again later. You can still try to rob the vault.") from error
        except psycopg.Error as error:
            log.error(json.dumps({"event": "database_error", "error": type(error).__name__}))
            raise HTTPException(503, "The database is not available right now.") from error
        log.info(json.dumps({"event": "ask", "ok": "rows" in result, "ms": round((time.perf_counter() - start) * 1000)}))
        return result

    @app.post("/api/sql", dependencies=[Depends(limited)])
    def try_sql(body: Sql):
        """Lets visitors attack the locks directly, without the AI in between."""
        try:
            result = {"blocked": None, **run(database, check(body.sql))}
        except Blocked as error:
            result = {"blocked": str(error)}
        except psycopg.errors.QueryCanceled:
            result = {"blocked": "The query took too long and was stopped."}
        except (psycopg.ProgrammingError, psycopg.DataError) as error:
            result = {"blocked": f"The database refused it: {error.diag.message_primary}"}
        except psycopg.Error as error:
            raise HTTPException(503, "The database is not available right now.") from error
        log.info(json.dumps({"event": "sql", "blocked": bool(result["blocked"])}))
        return result

    @app.get("/api/map")
    def view_map(request: Request):
        """What questions can be about. The data never changes while the app runs, so the database is asked only once."""
        count(request, looks)
        try:
            known_map[:] = known_map or read_map(database)
        except psycopg.Error as error:
            raise HTTPException(503, "The database is not available right now.") from error
        return {"views": known_map}

    @app.get("/health")
    def health(request: Request):
        # Without a made-up header, "proxies" is the right number for TRUST_PROXY.
        seen_by = request.headers.get("x-forwarded-for")
        return {"status": "ok", "llm": llm.model if llm else None, "proxies": len(seen_by.split(",")) if seen_by else 0}

    @app.get("/")
    def home():
        return FileResponse(STATIC / "index.html")

    return app
