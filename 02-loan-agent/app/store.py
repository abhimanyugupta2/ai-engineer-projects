"""The database: made-up customers, their unfinished applications, callbacks and hand-overs."""
import sqlite3
import threading
from datetime import date, datetime, time, timedelta
from pathlib import Path

STEPS = {   # the only explanations the agent may give about a step
    "pan_card": ("PAN card photo", "Take a clear photo of the front of your PAN card. All four corners must be visible. Upload it as JPG or PDF, up to 5 MB."),
    "bank_statement": ("bank statement", "Download the last 6 months' statement as a PDF from your bank's website or app and upload it without changing it."),
    "selfie": ("selfie check", "Open the application on a phone, allow the camera, and hold the phone at eye level in good light."),
    "income_proof": ("income proof", "Salaried: upload your last 3 payslips. Self-employed: upload your latest income tax return."),
    "e_sign": ("e-signature", "Open the e-sign link in your application and enter the one-time code sent to your registered mobile. Never share that code with anyone, including us."),
}
CUSTOMERS = [   # invented people
    ("C01", "Asha", 200000, "pan_card"), ("C02", "Rohan", 350000, "bank_statement"),
    ("C03", "Meera", 150000, "selfie"), ("C04", "Kabir", 500000, "income_proof"),
    ("C05", "Divya", 275000, "e_sign"), ("C06", "Imran", 120000, "bank_statement"),
    ("C07", "Neha", 425000, "pan_card"), ("C08", "Arjun", 90000, "income_proof"),
    ("C09", "Fatima", 310000, "e_sign"), ("C10", "Vikram", 180000, "selfie"),
]
OPEN, CLOSE, MAX_DAYS = time(10), time(18), 14


class Store:
    def __init__(self, path: str | Path = ":memory:"):
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.RLock()
        with self.lock, self.db:
            self.db.executescript("""
                CREATE TABLE IF NOT EXISTS customers(id TEXT PRIMARY KEY, name TEXT, amount INT, missing TEXT);
                CREATE TABLE IF NOT EXISTS sessions(id TEXT PRIMARY KEY, customer TEXT REFERENCES customers(id));
                CREATE TABLE IF NOT EXISTS callbacks(customer TEXT PRIMARY KEY, slot TEXT, reason TEXT);
                CREATE TABLE IF NOT EXISTS demo_calls(chat TEXT PRIMARY KEY, customer TEXT, slot TEXT, reason TEXT);
                CREATE TABLE IF NOT EXISTS handovers(id INTEGER PRIMARY KEY, customer TEXT, reason TEXT);""")
            self.db.executemany("INSERT OR IGNORE INTO customers VALUES(?,?,?,?)", CUSTOMERS)

    def rows(self, sql: str, *args) -> list[dict]:
        with self.lock:
            return [dict(r) for r in self.db.execute(sql, args)]

    def run(self, sql: str, *args) -> None:
        with self.lock, self.db:
            self.db.execute(sql, args)

    def application(self, customer: str, demo_chat: str | None = None) -> dict:
        found = self.rows("SELECT * FROM customers WHERE id=?", customer)[0]
        booked = (self.rows("SELECT slot FROM demo_calls WHERE chat=?", demo_chat) if demo_chat else
                  self.rows("SELECT slot FROM callbacks WHERE customer=?", customer))
        return {"name": found["name"], "amount_inr": found["amount"], "status": "incomplete",
                "missing_step": found["missing"], "missing_step_name": STEPS[found["missing"]][0], "how_to_finish": STEPS[found["missing"]][1],
                "callback_booked": booked[0]["slot"] if booked else None}

    def book(self, customer: str, slot: datetime, reason: str, demo_chat: str | None = None) -> None:
        if demo_chat:       # many visitors play the same customer, so each demo chat keeps its own call
            return self.run("INSERT OR REPLACE INTO demo_calls VALUES(?,?,?,?)", demo_chat, customer,
                            slot.isoformat(timespec="minutes"), reason)
        # One callback per customer: booking again moves it instead of adding a second call.
        self.run("INSERT INTO callbacks VALUES(?,?,?) ON CONFLICT(customer) DO UPDATE SET slot=excluded.slot, "
                 "reason=excluded.reason", customer, slot.isoformat(timespec="minutes"), reason)

    def hand_over(self, customer: str, reason: str) -> None:
        self.run("INSERT INTO handovers(customer, reason) VALUES(?,?)", customer, reason)


def check_slot(day: date, at: time, today: date) -> str | None:
    """Return what is wrong with a callback time, or None if it is fine."""
    if not today < day <= today + timedelta(days=MAX_DAYS):
        return f"The date must be from {today + timedelta(days=1)} to {today + timedelta(days=MAX_DAYS)}."
    if day.weekday() >= 5:
        return "Callbacks are only on Monday to Friday."
    if not OPEN <= at < CLOSE:
        return "Callbacks are only between 10:00 and 18:00."
    return None
