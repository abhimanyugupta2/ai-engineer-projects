"""The web server: a chat page for customers and an approval page for staff."""
import json
import logging
import os
import secrets
import sqlite3
import threading
import time
from collections import defaultdict, deque
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from pydantic import BaseModel, Field

from .agent import NOT_BOOKED, SAFE_REPLY, build_agent
from .store import CLOSE, MAX_DAYS, OPEN, STEPS, Store

STATIC = Path(__file__).parent / "static"
logging.basicConfig(level=logging.INFO, format="%(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("loan-agent")


class NewChat(BaseModel):
    customer: str


class Message(BaseModel):
    message: str = Field(min_length=1, max_length=1000)


class Decision(BaseModel):
    approve: bool


def model_from_env():
    from langchain_openai import ChatOpenAI
    from openai import RateLimitError

    def connect(name: str, effort: str | None, retries: int = 1):
        return ChatOpenAI(base_url=os.environ["LLM_BASE_URL"], model=name, api_key=os.getenv("LLM_API_KEY") or "none", temperature=0,
                          max_tokens=1500 if effort else 400,       # its thinking counts as output, so leave room for both
                          reasoning_effort=effort or None, timeout=120, max_retries=retries)

    effort, backup = os.getenv("LLM_REASONING_EFFORT"), os.getenv("LLM_BACKUP_MODEL")
    if not backup:
        return connect(os.environ["LLM_MODEL"], effort)
    # Free limits are per model, so when one is used up, another can take over.
    return connect(os.environ["LLM_MODEL"], effort, 0).with_fallbacks(
        [connect(backup, os.getenv("LLM_BACKUP_EFFORT"))], exceptions_to_handle=(RateLimitError,))


def trail(messages: list) -> list[dict]:
    """What the agent did since the customer's last message, read from the saved chat and nothing else."""
    steps, calls = [], {}
    for m in messages:
        if isinstance(m, HumanMessage):
            steps, calls = [], {}
        elif isinstance(m, ToolMessage):
            result = json.loads(m.content)
            calls.get(m.tool_call_id, {}).update(result=next(iter(result)), **({"why": result["error"][:200]} if "error" in result else {}))
        elif isinstance(m, SystemMessage) or m.text == NOT_BOOKED:
            steps.append({"check": "call_not_booked"})
        elif m.text == SAFE_REPLY:
            steps.append({"check": "loan_promise"})
        for c in getattr(m, "tool_calls", []):
            calls[c["id"]] = {"tool": c["name"], **{k: str(c["args"][k])[:40] for k in ("step", "day", "at") if k in c["args"]}, "result": "waiting"}
            steps.append(calls[c["id"]])
    return steps


def create_app(model=None, data: str | None = None, staff_key: str | None = None, per_minute: int | None = None,
               demo_approve: bool | None = None) -> FastAPI:
    folder = data or os.getenv("DATA_DIR", "data")
    if folder != ":memory:":
        Path(folder).mkdir(parents=True, exist_ok=True)
    place = (lambda name: ":memory:") if folder == ":memory:" else (lambda name: str(Path(folder) / name))
    store = Store(place("loans.db"))
    saver = SqliteSaver(sqlite3.connect(place("chats.db"), check_same_thread=False))
    key = staff_key if staff_key is not None else os.getenv("STAFF_KEY", "")
    limit = per_minute or int(os.getenv("RATE_LIMIT", "20"))
    demo = os.getenv("DEMO_APPROVE") == "1" if demo_approve is None else demo_approve
    locks: dict[str, threading.Lock] = defaultdict(threading.Lock)
    seen: dict[str, deque] = defaultdict(deque)
    agent = build_agent(model or model_from_env(), store, saver)
    app = FastAPI(title="Loan follow-up agent")
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    def config(session: str) -> dict:
        found = store.rows("SELECT customer FROM sessions WHERE id=?", session)
        if not found:
            raise HTTPException(404, "Chat not found")
        return {"configurable": {"thread_id": session, "customer": found[0]["customer"], "demo_chat": session if demo else None}}

    def view(setup: dict) -> dict:
        state = agent.get_state(setup)
        waiting = [i.value for t in state.tasks for i in t.interrupts]
        messages = [{"from": "customer" if isinstance(m, HumanMessage) else "agent", "text": m.text}
                    for m in state.values.get("messages", [])
                    if isinstance(m, HumanMessage) or (isinstance(m, AIMessage) and not m.tool_calls)]
        return {"messages": messages, "waiting_for_staff": bool(waiting), "request": waiting[0] if waiting else None,
                "steps": trail(state.values.get("messages", []))}

    def run(setup: dict, value) -> dict:
        start = time.perf_counter()
        try:
            agent.invoke(value, setup)
        except Exception as error:
            log.error(json.dumps({"event": "agent_error", "error": type(error).__name__, "code": getattr(error, "code", None)}))
            raise HTTPException(503, "The assistant is not available right now. Please try again.") from error
        result = view(setup)
        log.info(json.dumps({"event": "turn", "ms": round((time.perf_counter() - start) * 1000),
                             "waiting": result["waiting_for_staff"]}))
        return result

    def settle(session: str, approve: bool) -> dict:
        setup = config(session)
        with locks[session]:
            if not view(setup)["waiting_for_staff"]:
                raise HTTPException(409, "This request was already handled")
            return run(setup, Command(resume=approve))

    def staff(x_staff_key: str = Header("")):
        if not key:
            raise HTTPException(503, "Set STAFF_KEY to use the staff page")
        if not secrets.compare_digest(x_staff_key.encode(), key.encode()):
            raise HTTPException(401, "Wrong staff key")

    proxies = int(os.getenv("TRUST_PROXY") or 0)       # how many proxies in front of us add to x-forwarded-for

    def limited(request: Request):
        who = request.client.host if request.client else "unknown"
        if proxies and request.headers.get("x-forwarded-for"):     # count from the end: visitors can fake the start
            who = request.headers["x-forwarded-for"].split(",")[-proxies:][0].strip()
        now, times = time.monotonic(), seen[who]
        while times and times[0] < now - 60:
            times.popleft()
        if len(times) >= limit:
            raise HTTPException(429, "Too many messages. Please wait a minute.")
        times.append(now)

    @app.get("/health")
    def health(request: Request):
        # Without a made-up header, "proxies" is the right number for TRUST_PROXY.
        seen_by = request.headers.get("x-forwarded-for")
        near = len(seen_by.split(",")) if seen_by else 0
        return {"status": "ok", "proxies": near}

    @app.get("/api/customers")
    def customers():
        # Made-up people, for the demo menu and the checklist beside the chat.
        return [{**c, "missing": STEPS[c["missing"]][0]} for c in
                store.rows("SELECT id, name, amount, missing FROM customers ORDER BY id")]

    @app.get("/api/settings")
    def settings():
        """Fixed facts the page shows: the official step texts, call hours, and whether visitors may play the staff."""
        return {"demo_approve": demo, "opens": f"{OPEN:%H:%M}", "closes": f"{CLOSE:%H:%M}", "max_days": MAX_DAYS,
                "steps": [{"id": k, "name": name, "how": how} for k, (name, how) in STEPS.items()]}

    @app.post("/api/chats", dependencies=[Depends(limited)])
    def new_chat(body: NewChat):
        if not store.rows("SELECT 1 FROM customers WHERE id=?", body.customer):
            raise HTTPException(404, "Customer not found")
        session = secrets.token_urlsafe(16)
        store.run("INSERT INTO sessions VALUES(?,?)", session, body.customer)
        return {"session": session}

    @app.get("/api/chats/{session}")
    def read_chat(session: str):
        # Look at the lock first: if no reply was being written, the chat read next is complete.
        setup, working = config(session), locks[session].locked()
        return {**view(setup), "working": working}

    @app.post("/api/chats/{session}", dependencies=[Depends(limited)])
    def send(session: str, body: Message):
        setup = config(session)
        with locks[session]:
            if view(setup)["waiting_for_staff"]:
                raise HTTPException(409, "A colleague is checking your request. Please wait a moment.")
            return run(setup, {"messages": [HumanMessage(body.message)], "rounds": 0, "decisions": {}, "corrected": False})

    @app.post("/api/chats/{session}/decision", dependencies=[Depends(limited)])
    def decide_own(session: str, body: Decision):
        """Demo only: the visitor plays the staff, for the chat whose secret id they hold and no other."""
        if not demo:
            raise HTTPException(403, "Only bank staff can decide this, on the staff page.")
        return settle(session, body.approve)

    @app.get("/api/staff/requests", dependencies=[Depends(staff)])
    def requests():
        out = []
        for row in store.rows("SELECT id FROM sessions ORDER BY rowid DESC"):      # newest first
            seen_view = view(config(row["id"]))
            if seen_view["waiting_for_staff"]:
                out.append({"session": row["id"], **seen_view["request"]})
        return out

    @app.get("/api/staff/done", dependencies=[Depends(staff)])
    def done():
        """Booked calls, and customers who asked for a person."""
        return {"callbacks": store.rows("SELECT customer, slot, reason FROM callbacks UNION ALL SELECT * FROM (SELECT customer, slot, "
                                        "reason FROM demo_calls ORDER BY rowid DESC LIMIT 50) ORDER BY slot"),
                "handovers": store.rows("SELECT customer, reason FROM handovers ORDER BY rowid DESC LIMIT 50")}

    @app.post("/api/staff/requests/{session}", dependencies=[Depends(staff)])
    def decide(session: str, body: Decision):
        return settle(session, body.approve)

    @app.get("/")
    def home():
        return FileResponse(STATIC / "index.html")

    @app.get("/staff")
    def staff_page():
        return FileResponse(STATIC / "staff.html")

    return app
