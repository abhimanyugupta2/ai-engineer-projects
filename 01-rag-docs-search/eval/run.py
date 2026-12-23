"""Compare the four search versions. Run from the project folder: python -m eval.run"""
import json
import statistics
import time
from pathlib import Path

from app.ingest import Passage, load_passages
from app.search import MODES, SearchEngine, load_models

from .questions import ANSWERABLE, UNANSWERABLE

ROOT = Path(__file__).resolve().parent.parent


def is_right(passage: Passage, pages: str, evidence: str) -> bool:
    return passage.page in pages.split("|") and any(e in passage.text for e in evidence.split("|"))


def score(ranks: list[int | None]) -> dict:
    n = len(ranks)
    return {"questions": n, "recall@1": round(sum(r == 1 for r in ranks) / n, 3),
            "recall@5": round(sum(r is not None and r <= 5 for r in ranks) / n, 3),
            "mrr@10": round(sum(1 / r for r in ranks if r) / n, 3)}


def main() -> None:
    passages = load_passages(ROOT / "data" / "handbook")
    for question, pages, evidence in ANSWERABLE:      # a typo here would unfairly count as a miss
        assert any(is_right(p, pages, evidence) for p in passages), f"No passage answers: {question}"
    embed, rerank = load_models()
    engine = SearchEngine(passages, embed, rerank, ROOT / "data" / "index.npz")
    engine.search("warm up")
    report: dict = {"passages": len(passages), "modes": {}, "misses": {}}
    for mode in [*MODES, "rerank + neighbours"]:
        ranks, times = [], []
        for question, pages, evidence in ANSWERABLE:
            start = time.perf_counter()
            hits = engine.search(question, k=10, mode=mode.split()[0])
            if "neighbours" in mode:
                hits = [(engine.with_neighbours(p), s) for p, s in hits]
            times.append((time.perf_counter() - start) * 1000)
            ranks.append(next((i for i, (p, _) in enumerate(hits, 1) if is_right(p, pages, evidence)), None))
        report["modes"][mode] = {"dev": score(ranks[::2]), "test": score(ranks[1::2]), "all": score(ranks),
                                 "median_ms": round(statistics.median(times), 1),
                                 "p95_ms": round(statistics.quantiles(times, n=20)[-1], 1)}
        report["misses"][mode] = [q for (q, _, _), r in zip(ANSWERABLE, ranks) if r is None or r > 5]

    # "Not found" cut-off: pick it on dev questions only, then check it on the test questions.
    yes = [engine.search(q, k=1)[0][1] for q, _, _ in ANSWERABLE]
    no = [engine.search(q, k=1)[0][1] for q in UNANSWERABLE]

    def balance(cut: float, good: list[float], bad: list[float]) -> float:
        return (sum(s >= cut for s in good) / len(good) + sum(s < cut for s in bad) / len(bad)) / 2

    cuts = [c / 4 for c in range(-48, 25)]
    top = max(balance(c, yes[::2], no[::2]) for c in cuts)
    best = [c for c in cuts if balance(c, yes[::2], no[::2]) == top]
    cut = best[len(best) // 2]
    report["cutoff"] = {"chosen_on_dev": cut,
                        "test_real_questions_accepted": f"{sum(s >= cut for s in yes[1::2])}/{len(yes[1::2])}",
                        "test_off_topic_refused": f"{sum(s < cut for s in no[1::2])}/{len(no[1::2])}"}
    (ROOT / "eval" / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
