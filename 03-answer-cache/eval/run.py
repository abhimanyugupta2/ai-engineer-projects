"""How often does the cache reuse an answer, and how often is that a mistake?   python -m eval.run

Part 1 uses real question pairs from Quora that people labelled "same meaning" or not (GLUE/QQP, downloaded).
The similarity cut-off is chosen on one half and reported on the other. Other ideas: eval/candidates.py.
Part 2 uses 60 short support questions we wrote ourselves, before seeing any score on them. Nothing was tuned on them.
Part 3 replays made-up traffic built from the second half of part 1. Its savings depend on how often questions
repeat, so three levels of repetition are shown.
"""
import json
import random
from pathlib import Path

import httpx
import numpy as np
import pyarrow.parquet as pq

from app.cache import Embedder, MemoryStore, SemanticCache, same_details

URL = "https://huggingface.co/datasets/nyu-mll/glue/resolve/main/qqp/validation-00000-of-00001.parquet"
HERE = Path(__file__).parent
PAIRS, TRAFFIC, TARGET = 5000, 2000, 0.90


def load() -> list[dict]:
    file = HERE / "qqp.parquet"
    if not file.exists():
        r = httpx.get(URL, follow_redirects=True, timeout=120).raise_for_status()
        file.write_bytes(r.content)
    rows = pq.read_table(file).to_pylist()
    return random.Random(7).sample(rows, PAIRS)


def measure(rows, scores, details, cut, guard) -> dict:
    same = np.array([r["label"] == 1 for r in rows])
    hit = (scores >= cut) & (details | (not guard))
    return {"reused": int(hit.sum()), "correct": int((hit & same).sum()),
            "precision": round(float((hit & same).sum() / hit.sum()), 3) if hit.any() else None,
            "caught": round(float((hit & same).sum() / same.sum()), 3)}


def replay(rows, vectors, cut, skew, exact_only) -> dict:
    """Popular questions come up more often (Zipf). Each time, one of the pair's two wordings is used."""
    rng = np.random.default_rng(1)
    weights = 1 / np.arange(1, len(rows) + 1) ** skew
    picks = rng.choice(len(rows), TRAFFIC, p=weights / weights.sum())
    meaning = {}                                     # question text -> id of its meaning
    for i, r in enumerate(rows):
        meaning.setdefault(r["question1"], i)
        meaning.setdefault(r["question2"], meaning[r["question1"]] if r["label"] == 1 else i + len(rows))
    cache = SemanticCache(lambda t: vectors[t[0]][None], MemoryStore(), 9 if exact_only else cut, limit=TRAFFIC)
    hits = wrong = 0
    for i in picks:
        q = rows[i][rng.choice(["question1", "question2"])]
        how, entry, vector = cache.find("eval", q)
        if entry:
            hits += 1
            wrong += meaning[entry["response"]["for"]] != meaning[q]
        else:
            cache.put("eval", q, vector, {"for": q})
    return {"calls_saved": f"{hits / TRAFFIC:.1%}", "wrong_answers": f"{wrong / TRAFFIC:.1%}"}


def score(rows, embed) -> tuple[dict, np.ndarray, np.ndarray]:
    texts = sorted({r[k] for r in rows for k in ("question1", "question2")})
    vectors = dict(zip(texts, embed(texts)))
    scores = np.array([float(vectors[r["question1"]] @ vectors[r["question2"]]) for r in rows])
    return vectors, scores, np.array([same_details(r["question1"], r["question2"]) for r in rows])


def main() -> None:
    rows, embed = load(), Embedder()
    vectors, scores, details = score(rows, embed)
    half = PAIRS // 2
    dev, test = (rows[:half], scores[:half], details[:half]), (rows[half:], scores[half:], details[half:])
    cuts = [round(x, 2) for x in np.arange(0.80, 1.0, 0.01)]
    right = {c: measure(*dev, c, True)["precision"] or 0 for c in cuts}
    good = [c for c in cuts if right[c] >= TARGET]
    cut = good[0] if good else max(cuts, key=right.get)
    own = [{"question1": a, "question2": b, "label": same} for a, b, same in json.loads((HERE / "support_pairs.json").read_text())]
    _, own_scores, own_details = score(own, embed)
    reused = (own_scores >= cut) & own_details
    wrong = [r for r, s, d in zip(*test) if s >= cut and d and r["label"] == 0]
    result = {"pairs": PAIRS, "chosen_cut_off": cut, "target_precision_met_on_dev": bool(good),
              "dev_by_cut_off": {str(c): measure(*dev, c, True) for c in cuts},
              "test": measure(*test, cut, True), "test_without_detail_check": measure(*test, cut, False),
              "own_support_pairs": {"pairs": len(own), "same_meaning": sum(r["label"] for r in own), **measure(own, own_scores, own_details, cut, True),
                                    "wrongly_reused": [[r["question1"], r["question2"]] for r, h in zip(own, reused) if h and not r["label"]],
                                    "wrongly_reused_without_detail_check": int(((own_scores >= cut) & [not r["label"] for r in own]).sum())},
              "traffic": {name: {"exact_only": replay(test[0], vectors, cut, skew, True), "with_meaning": replay(test[0], vectors, cut, skew, False)}
                          for name, skew in (("low repetition", 0.6), ("medium repetition", 0.9), ("high repetition", 1.2))}}
    (HERE / "results.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1), "\nReused, but labelled different:")
    for r in wrong:
        print(" -", r["question1"], "|", r["question2"])


if __name__ == "__main__":
    main()
