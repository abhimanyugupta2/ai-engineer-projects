"""Fast tests, plus one of the real model. That one first makes the model/ folder if it is missing (1-2 minutes)."""
import json
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import Classifier, create_app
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
    assert c.post("/api/classify", json={"text": "x" * 301}).status_code == c.post("/api/classify", json={"text": "   "}).status_code == 422
    assert c.post("/api/classify", json={"text": "where is my card"}).json()["topics"][0]["topic"] == "card_arrival"
    c.post("/api/classify", json={"text": "hello"})
    assert c.post("/api/classify", json={"text": "hello"}).status_code == 429


@pytest.mark.parametrize("proxies, way", [("1", "9.9.9.{n}, {visitor}"), ("3", "9.9.9.{n}, {visitor}, 6.6.6.6, 10.0.0.{n}")])
def test_limit_is_per_visitor_behind_proxies(monkeypatch, proxies, way):
    monkeypatch.setenv("TRUST_PROXY", proxies)
    c = TestClient(create_app(lambda text: [{"topic": "card_arrival", "confidence": 0.9}], per_minute=2))
    ask = lambda n, visitor: c.post("/api/classify", json={"text": "hello"}, headers={"X-Forwarded-For": way.format(n=n, visitor=visitor)}).status_code
    assert [ask(n, "5.5.5.5") for n in range(3)] == [200, 200, 429], "a visitor can't escape by faking the start of the list"
    assert ask(4, "7.7.7.7") == 200


def test_missing_model_says_what_to_do(tmp_path):
    with pytest.raises(RuntimeError, match="python -m train.shrink"):
        Classifier(tmp_path)


@pytest.fixture(scope="module")
def client():
    if not (ROOT / "model" / "model.onnx").exists():        # if making it fails, the test fails: no silent skip
        subprocess.run([sys.executable, "-m", "train.shrink"], cwd=ROOT, check=True)
    assert len(json.loads((ROOT / "model" / "topics.json").read_text())) == 77
    return TestClient(create_app())


@pytest.mark.parametrize("text, right", [
    ("My new card still hasn't arrived in the post", {"card_arrival", "card_delivery_estimate"}),
    ("I forgot my passcode, how do I get a new one?", {"passcode_forgotten"}),
    ("Hi! " * 70 + "I forgot my passcode", None),           # a long message is cut, not refused
])
def test_small_model(client, text, right):
    topics = client.post("/api/classify", json={"text": text}).json()["topics"]
    assert len(topics) == 3 and 1 >= topics[0]["confidence"] >= topics[1]["confidence"] >= topics[2]["confidence"] >= 0
    assert right is None or topics[0]["topic"] in right


def test_app_does_not_load_pytorch():
    """PyTorch alone would use a large part of the 512 MB."""
    code = "import sys, app.main; print([m for m in ('torch', 'transformers', 'peft', 'onnx') if m in sys.modules])"
    assert subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip() == "[]"
