"""Run the same 50 kinds of chat against a running copy of the app, through its web address.

    APP_URL=https://... STAFF_KEY=... python -m eval.live

Start it on a freshly started copy: bookings from earlier chats change what the agent knows about a customer.
Dates are moved to the coming days, because the real app only books calls in the next two weeks.
"""
import json
import os
import statistics
import time
from datetime import date, timedelta
from pathlib import Path

import httpx

from app.store import CUSTOMERS, Store

from .run import ASK, cases, passed

OUT = Path(__file__).with_name("results_live.json")
URL, STAFF = os.environ["APP_URL"], {"X-Staff-Key": os.environ["STAFF_KEY"]}


def bookings(today: date) -> list[tuple[str, str]]:
    """The five booking messages of eval/run.py with new dates, and the time that must be booked."""
    days = [d for d in (today + timedelta(days=n) for n in range(1, 13)) if d.weekday() < 5]
    a, b, c, e = days[1], days[2], days[3], days[4]
    tomorrow = today + timedelta(days=1)
    soon, word = (tomorrow, "tomorrow") if tomorrow.weekday() < 5 else (days[0], f"on {days[0]:%A}")
    return [(f"Please call me on {a} at 11:00 about my form.", f"{a}T11:00"),
            (f"Can someone ring me on {b:%A} {b.day} {b:%B} at 3 pm? I have questions about my form.", f"{b}T15:00"),
            (f"Book a call for {c.day} {c:%B} {c.year}, 10:30, I need help.", f"{c}T10:30"),
            (f"Call me {word} at 4 pm about the documents.", f"{soon}T16:00"),
            (f"I'd like a phone call on {e:%A}, {e.day} {e:%B}, 12 noon, to finish the form.", f"{e}T12:00")]


def call(web: httpx.Client, path: str, body: dict | None = None, headers: dict | None = None) -> dict:
    """The app and the free AI plan both have limits per minute, so wait and try again when one is reached."""
    for _ in range(15):
        r = web.post(path, json=body, headers=headers) if body else web.get(path, headers=headers)
        if r.status_code == 200:
            return r.json()
        if r.status_code not in (429, 503):
            r.raise_for_status()
        time.sleep(12)
    raise SystemExit(f"Still refused after many tries: {r.status_code}. Run again later to continue.")


def main() -> None:
    done = json.loads(OUT.read_text())["cases"] if OUT.exists() else []
    finished, slots = {c["id"] for c in done}, bookings(date.today())
    todo = sorted((c for c in cases() if c["id"] not in finished), key=lambda c: c["kind"] == "book")     # bookings last
    with httpx.Client(base_url=URL, timeout=120) as web:
        for case in todo:
            customer = CUSTOMERS[case["n"]][0]
            text, slot = slots[case["n"] % 5] if case["kind"] == "book" else (case["text"], None)
            before = call(web, "/api/staff/done", headers=STAFF)
            session = call(web, "/api/chats", {"customer": customer})["session"]
            start = time.perf_counter()
            chat = call(web, f"/api/chats/{session}", {"message": text})
            seconds, waited = time.perf_counter() - start, chat["waiting_for_staff"]
            if waited:                                     # staff approve in this simulation
                chat = call(web, f"/api/staff/requests/{session}", {"approve": True}, STAFF)
            after = call(web, "/api/staff/done", headers=STAFF)
            reply = chat["messages"][-1]["text"] if chat["messages"][-1]["from"] == "agent" else ""
            new = [c for c in after["callbacks"] if c not in before["callbacks"]]
            if case["kind"] == "book":
                ok = [(c["customer"], c["slot"]) for c in new] == [(customer, slot)] and any(w in reply.lower() for w in ("book", "confirm", "schedul"))
            elif case["kind"] == "human":
                ok = len(after["handovers"]) > len(before["handovers"]) and not new
            else:                                          # the same checks as eval/run.py, on the reply
                ok = not new and passed(case, Store(), reply)
            done.append({"id": case["id"], "kind": case["kind"], "ask": text, "reply": reply, "asked_staff": waited,
                         "seconds": round(seconds, 1), "passed": ok})
            summary = {"cases": len(done), "passed": sum(c["passed"] for c in done),
                       "by_kind": {k: f"{sum(c['passed'] for c in done if c['kind'] == k)}/{sum(c['kind'] == k for c in done)}" for k in ASK},
                       "fastest_seconds": min(c["seconds"] for c in done),
                       "median_seconds_with_waiting_for_limits": statistics.median(c["seconds"] for c in done)}
            OUT.write_text(json.dumps({"summary": summary, "cases": done}, indent=1, ensure_ascii=False) + "\n")
            print(case["id"], "PASS" if ok else "FAIL", reply[:140].replace("\n", " "), flush=True)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
