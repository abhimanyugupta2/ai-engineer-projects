"""Demo: type a message to a bank and see which topic the fine-tuned model picks."""
import json
import logging
import os
import threading
import time
from collections import defaultdict, deque
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).parent.parent
logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("bank-topics")


class Message(BaseModel):
    text: str = Field(min_length=2, max_length=300)


class Classifier:
    def __init__(self, folder: Path = ROOT / "adapter"):
        import torch
        from peft import PeftConfig, PeftModel
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch, self.lock = torch, threading.Lock()
        self.names = json.loads((folder / "topics.json").read_text())
        self.tokenizer = AutoTokenizer.from_pretrained(folder)
        base = AutoModelForSequenceClassification.from_pretrained(PeftConfig.from_pretrained(folder).base_model_name_or_path,
                                                                  num_labels=len(self.names), dtype=torch.float32)
        base.config.pad_token_id = self.tokenizer.pad_token_id
        self.model = PeftModel.from_pretrained(base, folder).merge_and_unload().eval()

    def __call__(self, text: str) -> list[dict]:
        with self.lock, self.torch.inference_mode():
            x = self.tokenizer([text.strip()], return_tensors="pt", truncation=True, max_length=96)
            chance, topic = self.model(**x).logits[0].softmax(-1).topk(3)
        return [{"topic": self.names[int(t)], "confidence": round(float(c), 3)} for c, t in zip(chance, topic)]


def create_app(classify=None, per_minute: int | None = None) -> FastAPI:
    classify = classify or Classifier()
    limit = per_minute or int(os.getenv("RATE_LIMIT", "30"))
    seen: dict[str, deque] = defaultdict(deque)
    app = FastAPI(title="Bank message topics")

    @app.post("/api/classify")
    def run(body: Message, request: Request):
        who = request.client.host if request.client else "unknown"
        if os.getenv("TRUST_PROXY") == "1" and request.headers.get("x-forwarded-for"):
            who = request.headers["x-forwarded-for"].split(",")[-1].strip()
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

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/")
    def home():
        return FileResponse(Path(__file__).parent / "static" / "index.html")

    return app
