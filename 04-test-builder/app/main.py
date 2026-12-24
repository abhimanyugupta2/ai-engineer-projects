"""The exam desk: mark and re-mark the exam, try the clean-up on your own lines, and review drafts with a key."""
import json
import logging
import os
import secrets
import sqlite3
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field, StringConstraints, ValidationError

from .build import draft_cases, read_logs, redact

HERE = Path(__file__).parent
SAMPLE = HERE.parent / "sample"
MAX_BYTES = 5_000_000
MAX_PRACTICE_BYTES = 12_000     # 8 lines of 300 characters, with room for accents
logging.basicConfig(level=logging.INFO, format="%(message)s")


class Review(BaseModel):
    keep: bool
    question: str = Field(min_length=3, max_length=500)
    refuse: bool
    page: str = Field("", max_length=500)
    must_include: str = Field("", max_length=200)


class Practice(BaseModel):
    lines: list[Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=300)]] = Field(min_length=1, max_length=8)


def exam_record() -> dict:
    """Every exam question with what project 1 really found and scored, so the page can re-mark it for any cut-off."""
    cases = [json.loads(x) for x in (SAMPLE / "exam.jsonl").read_text().splitlines() if x.strip()]
    record = json.loads((SAMPLE / "search-record.json").read_text())
    found, old = {c["id"]: c for c in record["cases"]}, json.loads((SAMPLE / "baseline.json").read_text())
    return record | {"to_beat": old["right"], "allow": 0.03, "cases": [
        {"id": c["id"], "question": c["question"], "refuse": c["refuse"], "pages": c["pages"]} | found[c["id"]] for c in cases]}


def fastembed():
    from fastembed import TextEmbedding
    import numpy as np
    model = TextEmbedding("BAAI/bge-small-en-v1.5")

    def embed(texts):
        v = np.array(list(model.embed(texts)), dtype=np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)
    return embed


def create_app(embed=None, path: str | None = None, key: str | None = None, per_minute: int | None = None) -> FastAPI:
    path, key = path or os.getenv("DATABASE", "exam.db"), key if key is not None else os.getenv("REVIEW_KEY", "")
    db, lock = sqlite3.connect(path, check_same_thread=False), threading.Lock()
    db.execute("CREATE TABLE IF NOT EXISTS cases(id TEXT PRIMARY KEY, status TEXT NOT NULL, body TEXT NOT NULL)")
    embed = embed or fastembed()
    limit, proxies = per_minute or int(os.getenv("RATE_LIMIT", "10")), int(os.getenv("TRUST_PROXY") or 0)     # proxies in front that add to x-forwarded-for
    seen: dict[str, deque] = defaultdict(deque)
    one_at_a_time, record = threading.Lock(), exam_record()
    raw = {json.loads(x)["question"]: x for x in (SAMPLE / "handbook-search-log.jsonl").read_text().splitlines() if x.strip()}

    def rows(status: str) -> list[dict]:
        with lock:
            return [json.loads(b) for (b,) in db.execute("SELECT body FROM cases WHERE status = ? ORDER BY rowid", (status,))]

    def add(text: str) -> dict:
        events = read_logs(text)
        drafts = draft_cases(events, embed)
        with lock, db:       # a question already reviewed is not asked again
            new = sum(db.execute("INSERT OR IGNORE INTO cases VALUES (?, 'draft', ?)", (c["id"], json.dumps(c))).rowcount for c in drafts)
        return {"questions_read": len(events), "topics": len(drafts), "new_drafts": new}

    def reviewer(x_review_key: str = Header("")):
        if not key:
            raise HTTPException(503, "Set REVIEW_KEY on the server to review.")
        if not secrets.compare_digest(x_review_key.encode(), key.encode()):
            raise HTTPException(401, "Wrong review key")

    async def practice_lines(request: Request) -> list[str]:
        """Count the visitor first, then read a small body, so nobody can fill the memory."""
        nonlocal seen
        who = request.client.host if request.client else "unknown"
        if proxies and request.headers.get("x-forwarded-for"):     # count from the end: visitors can fake the start
            who = request.headers["x-forwarded-for"].split(",")[-proxies:][0].strip()
        now = time.monotonic()
        if len(seen) > 5000:       # forget idle visitors
            seen = defaultdict(deque, {k: v for k, v in seen.items() if v and v[-1] > now - 60})
        times = seen[who]
        while times and times[0] < now - 60:
            times.popleft()
        if len(times) >= limit:
            raise HTTPException(429, "Too many tries. Please wait a minute.")
        times.append(now)
        body = b""
        async for part in request.stream():
            body += part
            if len(body) > MAX_PRACTICE_BYTES:
                raise HTTPException(413, "That is too much text. Use up to 8 lines of 300 characters.")
        try:
            return Practice.model_validate_json(body).lines
        except ValidationError:
            raise HTTPException(422, "Use 1 to 8 lines, each with 2 to 300 characters.") from None

    @asynccontextmanager
    async def start(app: FastAPI):
        with lock:
            empty = db.execute("SELECT count(*) FROM cases").fetchone()[0] == 0
        if empty and os.getenv("LOAD_SAMPLE", "1") == "1":
            sample = [json.loads(x) for x in (SAMPLE / "exam.jsonl").read_text().splitlines() if x.strip()]
            with lock, db:
                db.executemany("INSERT INTO cases VALUES (?, 'approved', ?)", [(c["id"], json.dumps(c)) for c in sample])
            add((SAMPLE / "handbook-search-log.jsonl").read_text())
        yield

    app = FastAPI(title="Test builder", lifespan=start)
    app.add_middleware(GZipMiddleware, minimum_size=2000, compresslevel=5)      # the page and the scores shrink to a third

    @app.post("/api/logs", dependencies=[Depends(reviewer)])
    async def logs(request: Request):
        body = b""
        async for part in request.stream():
            body += part
            if len(body) > MAX_BYTES:
                raise HTTPException(413, "The log file is larger than 5 MB.")
        return add(body.decode("utf-8", "replace"))

    @app.post("/api/practice")
    def practice(lines: list[str] = Depends(practice_lines)):
        """The real clean-up and drafting on a visitor's own lines. Nothing is stored or logged."""
        events, clean = [], []
        for line in lines:      # a sample question brings its real log line; other JSON must be a log line; the rest are plain questions
            line = raw.get(line, line)
            found = read_logs(line) if "{" in line else read_logs(json.dumps({"event": "ask", "question": line, "passages": ["?"]}))
            events += found
            clean.append(found[0]["question"] if found else None)
        if not one_at_a_time.acquire(timeout=20):       # the model is shared, and the server is small
            raise HTTPException(503, "The desk is busy. Please try again in a moment.")
        try:
            drafts = draft_cases(events, embed)
        finally:
            one_at_a_time.release()
        for d in drafts:
            d["pages"] = [p for p in d["pages"] if p != "?"]        # "?" = nobody knows what the app found for a typed line
        return {"clean": clean, "drafts": drafts}

    @app.get("/api/practice")
    def practice_drafts():
        """Eight real drafts from the sample log, for the practice pile."""
        return FileResponse(SAMPLE / "practice-drafts.json")

    @app.get("/api/record")
    def exam_scores():
        return record

    @app.get("/api/cases")
    def cases():
        """Open to everyone, so only approved questions leave the server."""
        approved = rows("approved")
        with lock:
            waiting = db.execute("SELECT count(*) FROM cases WHERE status = 'draft'").fetchone()[0]
        return {"approved": approved, "waiting": waiting}

    @app.get("/api/drafts", dependencies=[Depends(reviewer)])
    def drafts():
        return rows("draft")

    @app.post("/api/cases/{case_id}", dependencies=[Depends(reviewer)])
    def review(case_id: str, r: Review):
        with lock, db:
            found = db.execute("SELECT body FROM cases WHERE id = ? AND status = 'draft'", (case_id,)).fetchone()
            if not found:
                raise HTTPException(404, "This draft was already reviewed or does not exist.")
            if r.keep and not r.refuse and not (r.page.strip() or r.must_include.strip()):
                raise HTTPException(400, "Give the right page or a key fact, or mark it as not answerable.")
            case = json.loads(found[0]) | {"question": redact(r.question), "refuse": r.refuse, "must_include": "" if r.refuse else r.must_include.strip(),
                                           "pages": [r.page.strip()] if r.page.strip() and not r.refuse else []}
            db.execute("UPDATE cases SET status = ?, body = ? WHERE id = ?", ("approved" if r.keep else "rejected", json.dumps(case), case_id))
        return {"ok": True}

    @app.get("/exam.jsonl", response_class=PlainTextResponse)
    def exam():
        fields = ("id", "question", "refuse", "pages", "must_include")
        return "".join(json.dumps({k: c[k] for k in fields}) + "\n" for c in rows("approved"))

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/")
    def home():
        return FileResponse(HERE / "static" / "index.html")

    return app
