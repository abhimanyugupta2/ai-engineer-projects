"""Does a second opinion from an AI catch more rewordings, and is it right?   APP_URL=https://... python -m eval.second_opinion

Asks a live site (with CHECK_MODEL set) to compare pairs, through the same code that the cache uses:
- choosing: 60 pairs from the choosing half of the Quora data, only to see that the instructions work
- unseen: 200 random pairs from the untouched half that score 0.80 to 0.97 and have matching details, so they need a second opinion.
  Pairs above 0.97 are reused and pairs below 0.80 refused without it, so the total for the whole half can be worked out.
- own: our own 60 support questions
It waits for the site's limits, so it takes about 15 minutes. Run it again to continue. OUT is the name of the results file.
"""
import json
import os
import random
import time
from pathlib import Path

import httpx
import numpy as np

from app.cache import Embedder
from app.main import MAYBE, THRESHOLD

from .run import PAIRS, load, score

OUT = Path(__file__).with_name(os.getenv("OUT", "second_opinion.json"))


def compare(first: str, second: str) -> dict:
    for _ in range(30):
        r = httpx.post(os.environ["APP_URL"] + "/api/compare", json={"first": first, "second": second}, timeout=120)
        if r.status_code == 200:
            d = r.json()
            if d["reuse"] or d["checked"] is not None or not d["same_details"] or d["score"] < MAYBE:
                return d                                # otherwise the AI had no time for us: wait and ask again
        time.sleep(8)
    raise SystemExit("The site or its AI keeps saying no. Run this again later to continue.")


def ask_all(name: str, pairs: list, saved: dict) -> list:
    done = saved.setdefault(name, [])
    for first, second, same in pairs[len(done):]:
        d = compare(first, second)
        done.append({"first": first, "second": second, "same": same, "score": d["score"], "checked": d["checked"], "reuse": d["reuse"]})
        OUT.write_text(json.dumps(saved, indent=1) + "\n")
    return done


def main() -> None:
    saved = json.loads(OUT.read_text()) if OUT.exists() else {}
    rows = load()
    _, scores, details = score(rows, Embedder())
    half, unsure = PAIRS // 2, (scores >= MAYBE) & (scores < THRESHOLD) & details
    pick = lambda ids, n: [(rows[i]["question1"], rows[i]["question2"], rows[i]["label"]) for i in random.Random(3).sample(list(ids), n)]
    choosing = ask_all("choosing", pick(np.flatnonzero(unsure[:half]), 60), saved)
    own = ask_all("own", json.loads(OUT.with_name("support_pairs.json").read_text()), saved)
    unseen = ask_all("unseen", pick(half + np.flatnonzero(unsure[half:]), 200), saved)

    labels = np.array([r["label"] for r in rows[half:]])
    sure = (scores[half:] >= THRESHOLD) & details[half:]
    weight = unsure[half:].sum() / len(unseen)          # each sampled pair stands for this many
    reused = sure.sum() + weight * sum(c["reuse"] for c in unseen)
    right = (sure & (labels == 1)).sum() + weight * sum(c["reuse"] and c["same"] for c in unseen)
    count = lambda cases: {"pairs": len(cases), "same_meaning": sum(c["same"] for c in cases), "reused": sum(c["reuse"] for c in cases),
                           "reused_and_right": sum(bool(c["reuse"] and c["same"]) for c in cases)}
    saved["summary"] = {"choosing_sample": count(choosing), "own": count(own), "unseen_sample": count(unseen),
                        "unseen_half_worked_out": {"right_when_reused": round(float(right / reused), 3), "caught": round(float(right / labels.sum()), 3),
                                                   "pairs_needing_a_check": round(float(unsure[half:].mean()), 3)}}
    OUT.write_text(json.dumps(saved, indent=1) + "\n")
    print(json.dumps(saved["summary"], indent=1))
    for c in [c for name in ("own", "unseen") for c in saved[name] if c["reuse"] != bool(c["same"])]:
        print("reused, labelled different:" if c["reuse"] else "missed:", c["first"], "|", c["second"])


if __name__ == "__main__":
    main()
