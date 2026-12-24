"""Create the demo data and the read-only account.

app/start.py does this when the server starts. To do it by hand: python -m app.setup
WARNING: by hand, it always recreates the schemas "chat" and "private".
Needs ADMIN_DATABASE_URL (the owner account, used only here) and READER_PASSWORD (you choose it).
"""
import hashlib
import os
from pathlib import Path

import psycopg
from psycopg import sql

READER = "chat_reader"
DATA, ACCOUNT = (Path(__file__).with_name(name).read_text() for name in ("setup.sql", "account.sql"))
MARK = "safe-db-chat demo data"
LOCK = 6_062_026        # any fixed number: two copies starting at once must ask for the same one


class NotOurs(Exception):
    """The database has other people's data where ours would go."""


def finished_mark(db: psycopg.Connection) -> str:
    """What a finished setup looks like: this version of setup.sql, and how many rows each table has."""
    rows = db.execute("""SELECT (SELECT count(*) FROM chat.customers), (SELECT count(*) FROM chat.loans),
        (SELECT count(*) FROM chat.payments), (SELECT count(*) FROM private.staff_notes)""").fetchone()
    return f"{MARK} {hashlib.sha256(DATA.encode()).hexdigest()[:12]} {rows}"


def is_finished(db: psycopg.Connection) -> bool:
    try:
        with db.transaction():
            found = db.execute("SELECT obj_description(to_regnamespace('chat'), 'pg_namespace')").fetchone()[0]
            return bool(found) and found == finished_mark(db)
    except psycopg.errors.UndefinedTable:
        return False


def setup(admin_url: str, reader_password: str, keep: bool = False) -> bool:
    """All or nothing, one copy at a time. With keep, finished data is left alone. Returns True if it made the data."""
    with psycopg.connect(admin_url, connect_timeout=10) as db:
        db.execute("SET LOCAL lock_timeout = '60s'")
        db.execute("SELECT pg_advisory_xact_lock(%s)", [LOCK])
        make = not (keep and is_finished(db))
        if make:
            if keep and db.execute("""SELECT EXISTS (SELECT FROM pg_namespace n JOIN pg_depend d ON d.refobjid = n.oid
                    AND d.refclassid = 'pg_namespace'::regclass WHERE n.nspname IN ('chat', 'private')
                    AND NOT starts_with(coalesce(obj_description(n.oid, 'pg_namespace'), ''), %s))""", [MARK]).fetchone()[0]:
                raise NotOurs
            db.execute(DATA)
            db.execute(sql.SQL("COMMENT ON SCHEMA chat IS {}").format(finished_mark(db)))
        db.execute(ACCOUNT)
        # Scrambled here, so the real password never reaches the database's logs.
        scrambled = db.pgconn.encrypt_password(reader_password.encode(), READER.encode(), b"scram-sha-256").decode()
        db.execute(sql.SQL("ALTER ROLE {} PASSWORD {}").format(sql.Identifier(READER), scrambled))
        name = sql.Identifier(db.info.dbname)
        db.execute(sql.SQL("REVOKE ALL ON DATABASE {} FROM PUBLIC").format(name))
        db.execute(sql.SQL("GRANT CONNECT ON DATABASE {} TO {}").format(name, sql.Identifier(READER)))
        return make


if __name__ == "__main__":
    setup(os.environ["ADMIN_DATABASE_URL"], os.environ["READER_PASSWORD"])
    print("Ready. Point DATABASE_URL at the same database with the user chat_reader.")
