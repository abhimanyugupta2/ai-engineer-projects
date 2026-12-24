"""Step 2: find the best passages. By exact words, by meaning, merged, then re-ordered."""
import os
import hashlib
import math
import re
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Callable

import numpy as np

from .ingest import Passage

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # bge asks for this
RRF_K = 60          # standard constant for Reciprocal Rank Fusion
CANDIDATES = int(os.getenv("CANDIDATES", "30"))     # how many merged results the slower reranker reads
MODES = ("bm25", "embeddings", "hybrid", "rerank")
STOPWORDS = frozenset(
    "a an and are as at be by can do does for from get had has have how i if in is it its me my of on or our "
    "should so that the their them they this to was we were what when where which who why will with you your".split())


def words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


class BM25:
    """Classic keyword search: rare words count more, and long passages get no unfair advantage."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        docs = [Counter(words(t)) for t in texts]
        lengths = np.array([sum(d.values()) for d in docs], dtype=np.float32)
        norm = k1 * (1 - b + b * lengths / max(float(lengths.mean()), 1e-9))
        found: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, doc in enumerate(docs):
            for word, count in doc.items():
                found[word].append((i, count))
        self.size = len(texts)
        self.weights: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for word, hits in found.items():
            ids = np.array([i for i, _ in hits])
            tf = np.array([c for _, c in hits], dtype=np.float32)
            idf = math.log((self.size - len(hits) + 0.5) / (len(hits) + 0.5) + 1)
            self.weights[word] = (ids, idf * tf * (k1 + 1) / (tf + norm[ids]))

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(self.size, dtype=np.float32)
        for word in set(words(query)):
            if word in self.weights:
                ids, weight = self.weights[word]
                out[ids] += weight
        return out


def ranked(scores: np.ndarray, only_positive: bool = False) -> list[int]:
    order = np.argsort(-scores, kind="stable")
    return [int(i) for i in order if not only_positive or scores[i] > 0]


def fuse(rankings: list[list[int]], k: int = RRF_K) -> list[int]:
    """Reciprocal Rank Fusion: merge by position, since the two kinds of score aren't comparable."""
    points: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, i in enumerate(ranking, 1):
            points[i] += 1 / (k + rank)
    return sorted(points, key=lambda i: -points[i])


class SearchEngine:
    def __init__(self, passages: list[Passage], embed: Callable[[list[str]], np.ndarray],
                 rerank: Callable[[str, list[str]], list[float]], cache: Path | None = None):
        if not passages:
            raise ValueError("No passages to search")
        self.passages, self._embed, self._rerank = passages, embed, rerank
        self.position = {p: i for i, p in enumerate(passages)}
        texts = [p.searchable for p in passages]
        self.bm25 = BM25(texts)
        self.vectors = self._load_vectors(texts, cache)

    def _load_vectors(self, texts: list[str], cache: Path | None) -> np.ndarray:
        """Embedding everything is slow, so keep it on disk until the documents or model change."""
        key = hashlib.sha256("\0".join([EMBED_MODEL, *texts]).encode()).hexdigest()
        if cache and cache.exists():
            with np.load(cache) as saved:
                if str(saved["key"]) == key:
                    return saved["vectors"]
        vectors = np.asarray(self._embed(texts), dtype=np.float32)
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, key=key, vectors=vectors)
        return vectors

    def search(self, query: str, k: int = 5, mode: str = "rerank", reworded: str = "") -> list[tuple[Passage, float]]:
        """Best k passages with a score. Scores from different modes are not comparable.
        `reworded` is the same question in other words: both are searched, and the reranker reads both."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if mode != "embeddings":
            keyword = self.bm25.scores(query)
            if mode == "bm25":
                return [(self.passages[i], float(keyword[i])) for i in ranked(keyword, True)[:k]]
        meaning = self.vectors @ np.asarray(self._embed([QUERY_PREFIX + query]))[0]
        if mode == "embeddings":
            return [(self.passages[i], float(meaning[i])) for i in ranked(meaning)[:k]]
        rankings = [ranked(keyword, True)[:100], ranked(meaning)[:100]]
        if reworded:
            rankings.append(ranked(self.bm25.scores(reworded), True)[:100])
            rankings.append(ranked(self.vectors @ np.asarray(self._embed([QUERY_PREFIX + reworded]))[0])[:100])
            query = f"{query} ({reworded})"
        merged = fuse(rankings)
        if mode == "hybrid":
            return [(self.passages[i], 1 / rank) for rank, i in enumerate(merged[:k], 1)]
        pool = merged[:CANDIDATES]
        scores = self._rerank(query, [self.passages[i].searchable for i in pool])
        best = sorted(zip(pool, scores), key=lambda pair: -pair[1])[:k]
        return [(self.passages[i], float(s)) for i, s in best]


    def with_neighbours(self, passage: Passage) -> Passage:
        """Add the passages just before and after from the same section. Long sections are cut into
        pieces, and the search often lands on the piece next to the one with the answer."""
        i = self.position[passage]
        near = [self.passages[j] for j in (i - 1, i, i + 1) if 0 <= j < len(self.passages)]
        text = "\n".join(p.text for p in near if (p.page, p.heading) == (passage.page, passage.heading))
        return replace(passage, text=text)


def load_models(threads: int | None = None):
    """The two small models. Both run on an ordinary CPU; no GPU or API key needed."""
    from fastembed import TextEmbedding
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    embedder = TextEmbedding(EMBED_MODEL, threads=threads)
    reranker = TextCrossEncoder(RERANK_MODEL, threads=threads)
    return (lambda texts: np.array(list(embedder.embed(texts, batch_size=32))),
            lambda query, texts: list(reranker.rerank(query, texts, batch_size=1)))
