"""Review page: upload logs, check each draft, download the exam."""
import json
import logging
import os
import secrets
import sqlite3
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field

from .build import draft_cases, read_logs, redact

HERE = Path(__file__).parent
MAX_BYTES = 5_000_000
logging.basicConfig(level=logging.INFO, format="%(message)s")


class Review(BaseModel):
    keep: bool
    question: str = Field(min_length=3, max_length=500)
    refuse: bool
    page: str = Field("", max_length=500)
    must_include: str = Field("", max_length=200)


def fastembed():
    from fastembed import TextEmbedding
    import numpy as np
    model = TextEmbedding("BAAI/bge-small-en-v1.5")

    def embed(texts):
        v = np.array(list(model.embed(texts)), dtype=np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)
    return embed


def create_app(embed=None, path: str | None = None, key: str | None = None) -> FastAPI:
    path, key = path or os.getenv("DATABASE", "exam.db"), key if key is not None else os.getenv("REVIEW_KEY", "")
    db, lock = sqlite3.connect(path, check_same_thread=False), threading.Lock()
    db.execute("CREATE TABLE IF NOT EXISTS cases(id TEXT PRIMARY KEY, status TEXT NOT NULL, body TEXT NOT NULL)")
    embed = embed or fastembed()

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

    @asynccontextmanager
    async def start(app: FastAPI):
        with lock:
            empty = db.execute("SELECT count(*) FROM cases").fetchone()[0] == 0
        if empty and os.getenv("LOAD_SAMPLE", "1") == "1":
            sample = [json.loads(x) for x in (HERE.parent / "sample" / "exam.jsonl").read_text().splitlines() if x.strip()]
            with lock, db:
                db.executemany("INSERT INTO cases VALUES (?, 'approved', ?)", [(c["id"], json.dumps(c)) for c in sample])
            add((HERE.parent / "sample" / "handbook-search-log.jsonl").read_text())
        yield

    app = FastAPI(title="Test builder", lifespan=start)

    @app.post("/api/logs", dependencies=[Depends(reviewer)])
    async def logs(request: Request):
        body = b""
        async for part in request.stream():
            body += part
            if len(body) > MAX_BYTES:
                raise HTTPException(413, "The log file is larger than 5 MB.")
        return add(body.decode("utf-8", "replace"))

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
