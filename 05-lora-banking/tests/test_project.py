"""Fast tests. The last one runs only if the trained adapter is present."""
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from train.data import split

ROOT = Path(__file__).parent.parent


def row(text, label):
    return {"text": text, "label": label, "label_text": f"topic{label}"}


def test_no_message_is_in_two_sets():
    train = [row(f"message {i}", i % 2) for i in range(100)] + [row("Message 5?", 1), row("in the test  set", 0)]
    a, b, test, names = split(train, [row("In the test set?", 0)])
    assert len(a) == 90 and len(b) == 10 and len(test) == 1 and names == ["topic0", "topic1"]
    assert not {t for t, _ in a} & {t for t, _ in b}
    assert split(train, [row("x", 0)])[0] == split(train, [row("x", 0)])[0]


def test_app():
    c = TestClient(create_app(lambda text: [{"topic": "card_arrival", "confidence": 0.9}], per_minute=2))
    assert c.get("/health").status_code == c.get("/").status_code == 200
    assert c.post("/api/classify", json={"text": "x" * 301}).status_code == 422
    assert c.post("/api/classify", json={"text": "where is my card"}).json()["topics"][0]["topic"] == "card_arrival"
    c.post("/api/classify", json={"text": "hello"})
    assert c.post("/api/classify", json={"text": "hello"}).status_code == 429


@pytest.mark.skipif(not (ROOT / "adapter" / "topics.json").exists(), reason="train first: python -m train.lora")
def test_trained_model():
    from app.main import Classifier
    model = Classifier()
    assert len(json.loads((ROOT / "adapter" / "topics.json").read_text())) == 77
    assert model("My new card still hasn't arrived in the post")[0]["topic"] in ("card_arrival", "card_delivery_estimate")
    assert model("I forgot my passcode, how do I get a new one?")[0]["topic"] == "passcode_forgotten"
