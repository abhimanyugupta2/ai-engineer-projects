"""Banking77: 13,000 short messages from bank customers, each with one of 77 topics (CC BY 4.0, PolyAI).

The test set is never used for training or for choosing settings.
"""
import io
import json
import random
from pathlib import Path

import httpx
import pyarrow.parquet as pq

REVISION = "18072d2685ea682290f7b8924d94c62acc19c0b2"      # a fixed copy, so results can be repeated
URL = f"https://huggingface.co/datasets/mteb/banking77/resolve/{REVISION}/data/{{}}-00000-of-00001.parquet"
CACHE = Path(__file__).parent.parent / "data"


def fetch(split: str) -> list[dict]:
    file = CACHE / f"{split}.parquet"
    if not file.exists():
        CACHE.mkdir(exist_ok=True)
        file.write_bytes(httpx.get(URL.format(split), follow_redirects=True, timeout=120).raise_for_status().content)
    return pq.read_table(io.BytesIO(file.read_bytes())).to_pylist()


def same(text: str) -> str:
    return " ".join(text.lower().split()).rstrip("?!. ")


def split(train: list[dict], test: list[dict], seed: int = 7, share: float = 0.1) -> tuple[list, list, list, list[str]]:
    """Remove training rows that repeat each other or a test row, then set 10% aside for choosing settings."""
    seen, clean = {same(r["text"]) for r in test}, []
    for r in train:
        if (key := same(r["text"])) not in seen:
            seen.add(key)
            clean.append((r["text"].strip(), int(r["label"])))
    names = {int(r["label"]): r["label_text"] for r in (*train, *test)}
    random.Random(seed).shuffle(clean)
    n = int(len(clean) * share)
    return clean[n:], clean[:n], [(r["text"].strip(), int(r["label"])) for r in test], [names[i] for i in range(len(names))]


def load():
    return split(fetch("train"), fetch("test"))


def save_result(name: str, result: dict) -> None:
    file = Path(__file__).parent.parent / "results.json"
    old = json.loads(file.read_text()) if file.exists() else {}
    file.write_text(json.dumps(old | {name: result}, indent=1) + "\n")
    print(name, json.dumps(result))
