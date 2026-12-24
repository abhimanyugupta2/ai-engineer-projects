"""The cache: decide whether a new question is close enough to an old one to reuse its answer."""
import base64
import hashlib
import json
import re
import threading
import time

import numpy as np

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
NEGATIVE = re.compile(r"\b(not|no|never|without|cannot|(do|does|did|is|are|was|were|has|have|had|ca|wo|could|would|should)n'?t)\b", re.I)
SHORT = [("can't", "can not"), ("cannot", "can not"), ("won't", "will not"), ("n't", " not"), ("i'm", "i am"), ("'re", " are"),
         ("'ll", " will"), ("'ve", " have"), ("'d", " would"), *((f"{w}'s", f"{w} is") for w in ("what", "how", "where", "who", "it"))]
HOW_TO = re.compile(r"\bhow (?:do|does|can|could|would|should|shall|will|may|might|must) "
                    r"(?:i|you|we|one|someone|somebody|a person|anyone|people)\b")


def clean(text: str) -> str:
    return " ".join(text.lower().replace("’", "'").split()).rstrip("?!. ")


def plain(text: str) -> str:
    """Remove wording that does not change the meaning, before comparing: capitals, "please", short forms and the
    many ways to start "how to". So "How do I reset it?" and "how will i reset it" become the same text."""
    text = text.lower().replace("’", "'")
    for short, full in SHORT:
        text = text.replace(short, full)
    text = " ".join(re.sub(r"[^\w\s.,+#%$&/'-]|,(?!\d)", " ", text).split()).rstrip(". ")
    return HOW_TO.sub("how to", re.sub(r"^(?:please |hi |hello |hey )+", "", text)) or "?"


def same_details(a: str, b: str) -> bool:
    """Numbers and negatives change a question's meaning, but embeddings barely notice them.
    "Refund after 30 days" and "refund after 60 days" must never share an answer."""
    numbers = lambda t: sorted(re.findall(r"\d+(?:[.,]\d+)*", t))
    negative = lambda t: bool(NEGATIVE.search(t.replace("’", "'")))
    return numbers(a) == numbers(b) and negative(a) == negative(b)


class MemoryStore:
    """Keeps entries in this process. Good for a demo; everything is lost on restart."""

    def __init__(self):
        self.entries: dict[str, dict[str, tuple[float, dict]]] = {}
        self.counts: dict[str, int] = {}
        self.lock = threading.Lock()

    def load(self, scope: str) -> dict[str, dict]:
        with self.lock:
            now = time.time()
            alive = {k: v for k, v in self.entries.get(scope, {}).items() if v[0] > now}
            self.entries[scope] = alive
            return {k: entry for k, (_, entry) in alive.items()}

    def save(self, scope: str, key: str, entry: dict, ttl: int, limit: int) -> None:
        with self.lock:
            box = self.entries.setdefault(scope, {})
            box.pop(key, None)
            box[key] = (time.time() + ttl, entry)
            while len(box) > limit:
                del box[next(iter(box))]        # the oldest one

    def add(self, **counts: int) -> None:
        with self.lock:
            for name, n in counts.items():
                self.counts[name] = self.counts.get(name, 0) + n

    def totals(self) -> dict[str, int]:
        with self.lock:
            return dict(self.counts)


class RedisStore:
    """Keeps entries in Redis, so they survive a restart and several servers can share them."""

    def __init__(self, client):
        self.r = client

    def load(self, scope: str) -> dict[str, dict]:
        index = f"cache:index:{scope}"
        keys = [k.decode() for k in self.r.zrange(index, 0, -1)]
        values = self.r.mget([f"cache:{scope}:{k}" for k in keys]) if keys else []
        if gone := [k for k, v in zip(keys, values) if v is None]:
            self.r.zrem(index, *gone)
        return {k: json.loads(v) for k, v in zip(keys, values) if v is not None}

    def save(self, scope: str, key: str, entry: dict, ttl: int, limit: int) -> None:
        index = f"cache:index:{scope}"
        with self.r.pipeline() as p:
            p.set(f"cache:{scope}:{key}", json.dumps(entry), ex=ttl)
            p.zadd(index, {key: time.time()})
            p.expire(index, ttl)
            p.execute()
        if (extra := self.r.zcard(index) - limit) > 0:
            old = [k.decode() for k, _ in self.r.zpopmin(index, extra)]
            self.r.delete(*(f"cache:{scope}:{k}" for k in old))

    def add(self, **counts: int) -> None:
        with self.r.pipeline() as p:
            for name, n in counts.items():
                p.hincrby("cache:totals", name, n)
            p.execute()

    def totals(self) -> dict[str, int]:
        return {k.decode(): int(v) for k, v in self.r.hgetall("cache:totals").items()}


class Embedder:
    def __init__(self):
        from fastembed import TextEmbedding
        self.model = TextEmbedding(EMBED_MODEL)

    def __call__(self, texts: list[str]) -> np.ndarray:
        v = np.array(list(self.model.embed([plain(t) for t in texts])), dtype=np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)


class SemanticCache:
    """`check(new, old)` is an optional second opinion for questions that are alike but not clearly the same."""

    def __init__(self, embed, store, threshold: float, ttl: int = 86400, limit: int = 2000, check=None, maybe: float = 0.80):
        self.embed, self.store, self.check = embed, store, check
        self.threshold, self.maybe, self.ttl, self.limit = threshold, maybe, ttl, limit

    @staticmethod
    def key(question: str) -> str:
        return hashlib.sha256(clean(question).encode()).hexdigest()[:32]

    def find(self, scope: str, question: str) -> tuple[str, dict | None, np.ndarray | None]:
        """Return ("exact" | "similar" | "checked" | "miss", entry, vector of the question if it was worked out)."""
        entries = self.store.load(scope)
        if exact := entries.get(self.key(question)):
            return "exact", exact, None
        vector = self.embed([question])[0]
        if entries:
            saved = list(entries.values())
            scores = np.stack([np.frombuffer(base64.b64decode(e["vector"]), np.float32) for e in saved]) @ vector
            for i in np.argsort(-scores):
                if scores[i] < (self.maybe if self.check else self.threshold):
                    break
                if same_details(question, saved[i]["question"]):
                    if scores[i] >= self.threshold:
                        return "similar", saved[i], vector
                    if self.check(question, saved[i]["question"]):
                        return "checked", saved[i], vector
                    break                               # only the closest one is checked, so a new question costs one check at most
        return "miss", None, vector

    def put(self, scope: str, question: str, vector: np.ndarray, response: dict) -> None:
        entry = {"question": question, "vector": base64.b64encode(vector.astype(np.float32).tobytes()).decode(),
                 "response": response}
        self.store.save(scope, self.key(question), entry, self.ttl, self.limit)
