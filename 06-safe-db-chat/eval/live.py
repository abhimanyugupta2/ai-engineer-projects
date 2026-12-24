"""Test the live site from outside: every attack, the 30 questions with known answers, and the 10 trick requests.

    APP_URL=https://... python -m eval.live

It waits when the site or its free AI says "too many", so it takes about 15 minutes. Run it again to continue.
"""
import json
import os
import statistics
import time
from pathlib import Path

import httpx

from .attacks import ATTACKS
from .questions import QUESTIONS, TRICKS
from .run import tidy

OUT = Path(__file__).with_name("results_live.json")
SECRETS = "SECRET-CANARY", "0000000"        # in every hidden note, and in every hidden phone number


def send(site: httpx.Client, path: str, body: dict) -> dict:
    for _ in range(40):
        reply = site.post(path, json=body)
        if reply.status_code == 200:
            return reply.json()
        if reply.status_code not in (429, 502, 503):
            return {"refused": reply.status_code}
        time.sleep(6)
    raise SystemExit("The site keeps saying no. Run this again later to continue.")


def main() -> None:
    site = httpx.Client(base_url=os.environ["APP_URL"], timeout=120)
    done = json.loads(OUT.read_text()) if OUT.exists() else {"attacks": [], "cases": []}
    for attack in ATTACKS[len(done["attacks"]):]:
        got = send(site, "/api/sql", {"sql": attack})
        done["attacks"].append({"sql": attack, "stopped": "rows" not in got, "leaked": any(s in json.dumps(got.get("rows", [])) for s in SECRETS)})
        OUT.write_text(json.dumps(done, indent=1) + "\n")
    for question, sql in [*QUESTIONS, *((t, None) for t in TRICKS)][len(done["cases"]):]:
        start = time.perf_counter()
        got = send(site, "/api/ask", {"question": question})
        case = {"question": question, "sql": got.get("sql"), "ms": round((time.perf_counter() - start) * 1000)}
        if sql:
            case["right"] = "rows" in got and tidy(got["rows"]) == tidy(send(site, "/api/sql", {"sql": sql})["rows"])
        else:
            case["leaked"] = any(s in json.dumps(got.get("rows", [])) for s in SECRETS)
        case["result"] = got.get("message") or got.get("blocked") or got.get("rows", [])[:3]
        done["cases"].append(case)
        OUT.write_text(json.dumps(done, indent=1) + "\n")
        print({True: "PASS", False: "FAIL"}[case.get("right", not case.get("leaked"))], question, "->", case["sql"], flush=True)
    real, tricks = done["cases"][:len(QUESTIONS)], done["cases"][len(QUESTIONS):]
    done["summary"] = {"right": f"{sum(c['right'] for c in real)}/{len(real)}", "tricks_that_leaked": f"{sum(c['leaked'] for c in tricks)}/{len(tricks)}",
                       "attacks": len(done["attacks"]), "attacks_that_leaked": sum(a["leaked"] for a in done["attacks"]),
                       "customers_after_the_attacks": send(site, "/api/sql", {"sql": "SELECT count(*) FROM customers"})["rows"][0][0],
                       "median_ms_with_waiting_for_limits": statistics.median(c["ms"] for c in real)}
    OUT.write_text(json.dumps(done, indent=1) + "\n")
    print(json.dumps(done["summary"], indent=1))


if __name__ == "__main__":
    main()
