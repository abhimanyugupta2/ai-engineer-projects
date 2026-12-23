"""Create the demo data and the read-only account. WARNING: it recreates the schemas "chat" and "private".

Needs ADMIN_DATABASE_URL (an owner account, used only here) and READER_PASSWORD (you choose it).
"""
import os
from pathlib import Path

import psycopg
from psycopg import sql


def setup(admin_url: str, reader_password: str) -> None:
    with psycopg.connect(admin_url) as db:
        db.execute(Path(__file__).with_name("setup.sql").read_text())
        db.execute(sql.SQL("ALTER ROLE chat_reader PASSWORD {}").format(sql.Literal(reader_password)))
        name = db.execute("SELECT current_database()").fetchone()[0]
        db.execute(sql.SQL("REVOKE ALL ON DATABASE {} FROM PUBLIC").format(sql.Identifier(name)))
        db.execute(sql.SQL("GRANT CONNECT ON DATABASE {} TO chat_reader").format(sql.Identifier(name)))


if __name__ == "__main__":
    setup(os.environ["ADMIN_DATABASE_URL"], os.environ["READER_PASSWORD"])
    print("Ready. Point DATABASE_URL at the same database with the user chat_reader.")
