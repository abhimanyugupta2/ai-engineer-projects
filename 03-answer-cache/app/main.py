"""A stand-in for any OpenAI-compatible API. Apps change one address, and repeat questions stop costing money."""
import hashlib
import json
import logging
import os
import secrets
import threading
import time
from collections import defaultdict, deque
from pathlib import Path

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from .cache import Embedder, MemoryStore, RedisStore, SemanticCache, same_details

STATIC = Path(__file__).parent / "static"
THRESHOLD = 0.97        # measured in eval/run.py: about 9 in 10 reused answers are right
logging.basicConfig(level=logging.INFO, format="%(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("answer-cache")


class Pair(BaseModel):
    first: str = Field(min_length=1, max_length=300)
    second: str = Field(min_length=1, max_length=300)


def cacheable(body: dict) -> str | None:
    """Return the question if this request is safe to cache, else None.

    Only a single plain question qualifies. In a longer chat "yes, do that" means something different every
    time, and tool calls or streams are not simple question-and-answer."""
    messages = body.get("messages") or []
    if body.get("stream") or body.get("tools") or body.get("functions") or (body.get("n") or 1) != 1:
        return None
    if [m.get("role") for m in messages] not in (["user"], ["system", "user"], ["developer", "user"]):
        return None
    text = messages[-1].get("content")
    return text if isinstance(text, str) and 0 < len(text.strip()) <= 2000 else None


def scope_of(caller: str, body: dict) -> str:
    """Answers are only shared between requests with the same caller, model, instructions and settings."""
    rest = {k: v for k, v in body.items() if k not in ("messages", "user")}
    rest["before"] = body["messages"][:-1]
    return hashlib.sha256(json.dumps([caller, rest], sort_keys=True).encode()).hexdigest()[:32]


def store_from_env():
    if not (url := os.getenv("REDIS_URL")):
        return MemoryStore()
    import redis
    return RedisStore(redis.Redis.from_url(url, socket_timeout=2, socket_connect_timeout=2))


def create_app(embed=None, store=None, upstream: httpx.Client | None = None, keys: str | None = None,
               per_minute: int | None = None) -> FastAPI:
    cache = SemanticCache(embed or Embedder(), store or store_from_env(), float(os.getenv("THRESHOLD", THRESHOLD)),
                          int(os.getenv("TTL_SECONDS", "86400")), int(os.getenv("MAX_ENTRIES", "2000")))
    base = os.getenv("LLM_BASE_URL", "").rstrip("/")
    secret = os.getenv("LLM_API_KEY", "")
    upstream = upstream or (httpx.Client(base_url=base + "/", timeout=120, headers={"Authorization": f"Bearer {secret}"} if secret else {})
                            if base else None)
    allowed = [k.strip() for k in (keys if keys is not None else os.getenv("CLIENT_KEYS", "")).split(",") if k.strip()]
    limit = per_minute or int(os.getenv("RATE_LIMIT", "30"))
    seen: dict[str, deque] = defaultdict(deque)
    locks = [threading.Lock() for _ in range(64)]
    app = FastAPI(title="Smart answer cache")

    def caller(authorization: str = Header("")) -> str:
        given = authorization.removeprefix("Bearer ").strip()
        for key in allowed:
            if secrets.compare_digest(given.encode(), key.encode()):
                return hashlib.sha256(key.encode()).hexdigest()
        raise HTTPException(401, "Unknown key. Set CLIENT_KEYS on the server and send one of them.")

    def limited(request: Request):
        who = request.client.host if request.client else "unknown"
        if os.getenv("TRUST_PROXY") == "1" and request.headers.get("x-forwarded-for"):
            who = request.headers["x-forwarded-for"].split(",")[-1].strip()
        now, times = time.monotonic(), seen[who]
        while times and times[0] < now - 60:
            times.popleft()
        if len(times) >= limit:
            raise HTTPException(429, "Too many tries. Please wait a minute.")
        times.append(now)

    def ask_upstream(body: dict) -> httpx.Response:
        if upstream is None:
            raise HTTPException(503, "Set LLM_BASE_URL to the AI service")
        try:
            return upstream.post("chat/completions", json=body)
        except httpx.HTTPError as error:
            raise HTTPException(502, "The AI service did not answer") from error

    def reply(response: dict, how: str, start: float) -> JSONResponse:
        log.info(json.dumps({"event": "request", "cache": how, "ms": round((time.perf_counter() - start) * 1000)}))
        return JSONResponse(response, headers={"X-Cache": how})

    @app.post("/v1/chat/completions")
    def chat(body: dict, who: str = Depends(caller)):
        start = time.perf_counter()
        if body.get("stream"):
            raise HTTPException(400, "Streaming is not supported yet. Send stream=false.")
        question = cacheable(body)
        if question is None:
            r = ask_upstream(body)
            count(skipped=1)
            return JSONResponse(r.json(), r.status_code, headers={"X-Cache": "skipped"})
        scope = scope_of(who, body)
        # The lock stops ten people asking the same new question at once from causing ten paid calls.
        with locks[int(hashlib.sha256((scope + cache.key(question)).encode()).hexdigest(), 16) % len(locks)]:
            try:
                how, entry, vector = cache.find(scope, question)
            except Exception as error:                       # a broken cache must never break the app using it
                log.error(json.dumps({"event": "cache_error", "error": type(error).__name__}))
                how, entry, vector = "error", None, None
            if entry:
                usage = entry["response"].get("usage") or {}
                count(**{how: 1, "tokens_saved": usage.get("total_tokens") or 0})
                return reply(entry["response"], how, start)
            r = ask_upstream(body)
            if r.status_code != 200:
                return JSONResponse(r.json(), r.status_code, headers={"X-Cache": how})
            response = r.json()
            finished = [c.get("finish_reason") for c in response.get("choices", [])] == ["stop"]
            if vector is not None and finished:              # never store cut-off or filtered answers
                try:
                    cache.put(scope, question, vector, response)
                except Exception as error:
                    log.error(json.dumps({"event": "cache_error", "error": type(error).__name__}))
            count(miss=1, tokens_paid=(response.get("usage") or {}).get("total_tokens") or 0)
            return reply(response, how, start)

    def count(**counts: int) -> None:
        try:
            cache.store.add(**counts)
        except Exception as error:
            log.error(json.dumps({"event": "cache_error", "error": type(error).__name__}))

    @app.get("/api/stats")
    def stats():
        t = cache.store.totals()
        hits, asked = t.get("exact", 0) + t.get("similar", 0), sum(t.get(k, 0) for k in ("exact", "similar", "miss"))
        return {**t, "hit_rate": round(hits / asked, 3) if asked else None}

    @app.post("/api/compare", dependencies=[Depends(limited)])
    def compare(pair: Pair):
        a, b = cache.embed([pair.first, pair.second])
        score, details = float(a @ b), same_details(pair.first, pair.second)
        return {"score": round(score, 3), "needed": cache.threshold, "same_details": details,
                "reuse": score >= cache.threshold and details}

    @app.get("/health")
    def health():
        return {"status": "ok", "store": type(cache.store).__name__, "llm": bool(upstream)}

    @app.get("/")
    def home():
        return FileResponse(STATIC / "index.html")

    return app
