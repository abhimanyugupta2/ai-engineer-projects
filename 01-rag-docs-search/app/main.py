"""Step 4: the web server. Run with: uvicorn app.main:app"""
import json
import logging
import os
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .answer import LLM, NOT_FOUND, LLMError, check_citations
from .ingest import load_passages
from .library import Library
from .search import SearchEngine, load_models

ROOT = Path(__file__).resolve().parent.parent
log = logging.getLogger("docs-search")
logging.basicConfig(level=logging.INFO, format="%(message)s")


class Limiter:
    """At most `limit` requests per visitor per `window` seconds, plus a daily cap on LLM calls."""

    def __init__(self, limit: int, daily: int, window: int = 60):
        self.limit, self.daily, self.window = limit, daily, window
        self.seen: dict[str, deque] = defaultdict(deque)
        self.day, self.calls, self.lock = "", 0, threading.Lock()

    def allow(self, who: str) -> bool:
        now = time.monotonic()
        with self.lock:
            if len(self.seen) > 10_000:       # forget idle visitors so memory can't grow forever
                self.seen = defaultdict(deque, {k: v for k, v in self.seen.items()
                                                if v and v[-1] > now - self.window})
            times = self.seen[who]
            while times and times[0] <= now - self.window:
                times.popleft()
            if len(times) >= self.limit:
                return False
            times.append(now)
            return True

    def spend(self) -> bool:
        today = datetime.now(timezone.utc).date().isoformat()
        with self.lock:
            if today != self.day:
                self.day, self.calls = today, 0
            if self.calls >= self.daily:
                return False
            self.calls += 1
            return True


def build_engine() -> SearchEngine:
    embed, rerank = load_models()
    return SearchEngine(load_passages(ROOT / "data" / "handbook"), embed, rerank,
                        ROOT / "data" / "index.npz")


def llm_from_env() -> LLM | None:
    if not os.getenv("LLM_BASE_URL") or not os.getenv("LLM_MODEL"):
        return None                          # the app still works as a search engine
    return LLM(os.environ["LLM_BASE_URL"], os.environ["LLM_MODEL"], os.getenv("LLM_API_KEY", ""))


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    write: bool = True                 # false: only show what the search finds, which saves AI use when measuring


def create_app(engine: SearchEngine | None = None, llm: LLM | None = None, *,
               limiter: Limiter | None = None, reading: Limiter | None = None, min_score: float | None = None, reword: bool | None = None) -> FastAPI:
    state = {"engine": engine, "llm": llm, "library": Library(engine) if engine else None}
    limiter = limiter or Limiter(int(os.getenv("RATE_LIMIT", "15")), int(os.getenv("DAILY_LLM_LIMIT", "500")))
    # Opening books costs almost nothing, so it has its own, higher limit and never uses up a visitor's questions.
    reading = reading or Limiter(int(os.getenv("READ_LIMIT", "120")), 0)
    # Reranker score below which we say "not found". Chosen on the dev questions; see eval/run.py.
    cutoff = float(os.getenv("MIN_SCORE", "-9.25")) if min_score is None else min_score
    proxies = int(os.getenv("TRUST_PROXY") or 0)       # how many proxies in front of us add to x-forwarded-for
    rewording = os.getenv("REWORD") == "1" if reword is None else reword

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if state["engine"] is None:
            state["engine"], state["llm"] = build_engine(), llm_from_env()
            state["library"] = Library(state["engine"])
        yield

    app = FastAPI(title="Handbook search", lifespan=lifespan)
    app.add_middleware(GZipMiddleware, minimum_size=2000, compresslevel=5)        # the thickest book is 84 KB

    def visitor(request: Request) -> str:
        if proxies and request.headers.get("x-forwarded-for"):     # count from the end: visitors can fake the start
            return request.headers["x-forwarded-for"].split(",")[-proxies:][0].strip()
        return request.client.host if request.client else "unknown"

    def may_read(request: Request, response: Response) -> None:
        if not reading.allow(visitor(request)):
            raise HTTPException(429, "Too many books at once. Please wait a minute.")
        response.headers["Cache-Control"] = "public, max-age=3600"

    @app.get("/health")
    def health(request: Request):
        # Without a made-up header, "proxies" is the right number for TRUST_PROXY.
        seen_by = request.headers.get("x-forwarded-for")
        near = len(seen_by.split(",")) if seen_by else 0
        return {"status": "ok", "passages": len(state["engine"].passages),
                "llm": state["llm"].model if state["llm"] else None, "proxies": near}

    @app.post("/api/ask")
    def ask(body: Question, request: Request):
        if not limiter.allow(visitor(request)):
            raise HTTPException(429, "Too many questions. Please wait a minute.")

        start = time.perf_counter()
        reworded = ""
        if state["llm"] and rewording and limiter.spend():
            try:
                reworded = state["llm"].reword(body.question)
            except LLMError as error:                     # the search still works without it
                log.warning(json.dumps({"event": "reword_error", "error": str(error)}))
        hits = state["engine"].search(body.question.strip(), k=5, reworded=reworded)
        searched = time.perf_counter()
        best = [p for p, score in hits if score >= cutoff]
        good = [state["engine"].with_neighbours(p) for p in best]
        note, used = None, []
        if not good:
            text = NOT_FOUND
        elif not body.write:
            text, note = None, "Search only."
        elif not state["llm"]:
            text, note = None, "No AI model is connected, so here are the best matching passages."
        elif not limiter.spend():
            text, note = None, "Today's AI answer limit is used up, so here are the best matching passages."
        else:
            try:
                text, used = check_citations(state["llm"].write(body.question, good), good)
            except LLMError as error:
                log.warning(json.dumps({"event": "llm_error", "error": str(error)}))
                text, note = None, "The AI model is not responding, so here are the best matching passages."
        end = time.perf_counter()
        timing = {"search_ms": round((searched - start) * 1000), "answer_ms": round((end - searched) * 1000)}
        # One JSON line per question. Project 4 reads these to build tests. No visitor address is stored.
        log.info(json.dumps({"event": "ask", "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                             "question": body.question, "reworded": reworded, "answer": text, "used": used,
                             "top_score": round(hits[0][1], 3) if hits else None,
                             "passages": [p.url for p in good], **timing}))
        return {"answer": text, "note": note, "searched_for": reworded, "timing": timing, "sources": [
            {"n": i, "title": p.title, "heading": p.heading, "url": p.url, "text": p.text, "used": i in used,
             **state["library"].find(best[i - 1])} for i, p in enumerate(good, 1)]}

    @app.get("/api/books")
    def books(request: Request, response: Response):
        may_read(request, response)
        return {"books": state["library"].shelf()}

    @app.get("/api/books/{book}")
    def one_book(book: int, request: Request, response: Response):
        may_read(request, response)
        if not 0 <= book < len(state["library"].books):
            raise HTTPException(404, "There is no such book.")
        return state["library"].read(book)

    @app.get("/api/words")
    def same_words(request: Request, response: Response, q: str = Query(min_length=3, max_length=500)):
        """Which books share words with the question. No AI, so the page can show it while the visitor types."""
        may_read(request, response)
        return {"books": state["library"].same_words(q)}

    @app.get("/")
    def home():
        return FileResponse(ROOT / "app" / "static" / "index.html")

    return app


app = create_app()
