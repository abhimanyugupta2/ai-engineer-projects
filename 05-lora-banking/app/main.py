"""Demo: type a message to a bank and see which topic the fine-tuned model picks."""
import json
import logging
import os
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Annotated

import numpy as np
import onnxruntime
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, StringConstraints
from tokenizers import Tokenizer

ROOT = Path(__file__).parent.parent
logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("bank-topics")


class Message(BaseModel):
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=300)]


class Classifier:
    """Runs the small copy of the trained model, made by train/shrink.py, one message at a time."""

    def __init__(self, folder: Path = ROOT / "model"):
        if not (folder / "model.onnx").exists():
            raise RuntimeError("The model/ folder is missing. Make it first: python -m train.shrink")
        self.names = json.loads((folder / "topics.json").read_text())
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(96)        # the same limit as in training
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.model, self.lock = onnxruntime.InferenceSession(folder / "model.onnx", options, providers=["CPUExecutionProvider"]), threading.Lock()

    def __call__(self, text: str) -> list[dict]:
        with self.lock:         # one at a time, so many visitors at once cannot fill the memory
            scores = self.model.run(None, {"input_ids": np.array([self.tokenizer.encode(text.strip()).ids])})[0][0]
        chance = np.exp(scores - scores.max())
        chance /= chance.sum()
        return [{"topic": self.names[t], "confidence": round(float(chance[t]), 3)} for t in np.argsort(-chance)[:3]]


def create_app(classify=None, per_minute: int | None = None) -> FastAPI:
    classify = classify or Classifier()
    limit = per_minute or int(os.getenv("RATE_LIMIT", "45"))
    proxies = int(os.getenv("TRUST_PROXY") or 0)       # how many proxies in front of us add to x-forwarded-for
    seen: dict[str, deque] = defaultdict(deque)
    app = FastAPI(title="Bank message topics")

    @app.post("/api/classify")
    def run(body: Message, request: Request):
        who = request.client.host if request.client else "unknown"
        if proxies and request.headers.get("x-forwarded-for"):     # count from the end: visitors can fake the start
            who = request.headers["x-forwarded-for"].split(",")[-proxies:][0].strip()
        now, times = time.monotonic(), seen[who]
        while times and times[0] < now - 60:
            times.popleft()
        if len(times) >= limit:
            raise HTTPException(429, "Too many messages. Please wait a minute.")
        times.append(now)
        start = time.perf_counter()
        topics = classify(body.text)
        ms = round((time.perf_counter() - start) * 1000)
        log.info(json.dumps({"event": "classify", "topic": topics[0]["topic"], "confidence": topics[0]["confidence"], "ms": ms}))
        return {"topics": topics, "ms": ms}

    @app.get("/api/extras")
    def extras():
        """Real test messages and measured results for the page, made by train/extras.py."""
        return FileResponse(Path(__file__).parent / "extras.json")

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/")
    def home():
        return FileResponse(Path(__file__).parent / "static" / "index.html")

    return app
