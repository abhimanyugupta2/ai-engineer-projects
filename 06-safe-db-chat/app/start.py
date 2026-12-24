"""Start the app. The Dockerfile runs this: python -m app.start

With ADMIN_DATABASE_URL and READER_PASSWORD it prepares the database first. Then it forgets both and turns into the
web server, which only ever knows the read-only account. With only DATABASE_URL it just starts the web server.
Database errors are explained in our own words, because the originals can contain parts of an address.
"""
import os
import sys
import time
from urllib.parse import quote, urlencode

import psycopg
from psycopg.conninfo import conninfo_to_dict

from .reader import TooStrong, check_reader
from .setup import READER, NotOurs, setup


class Stop(Exception):
    pass


def reader_url(admin_url: str, password: str) -> str:
    """The same database and options (such as sslmode), but with the read-only account."""
    parts = conninfo_to_dict(admin_url) | {"user": None, "password": None, "passfile": None}
    database = parts.pop("dbname", None) or conninfo_to_dict(admin_url).get("user", "")    # Postgres's own default
    options = {k: v for k, v in parts.items() if v is not None}     # host and port too, which suits every kind of host
    return f"postgresql://{READER}:{quote(password, safe='')}@/{quote(database, safe='')}?{urlencode(options, quote_via=quote)}"


def wait_for(url: str, name: str, seconds: float) -> None:
    end = time.monotonic() + seconds
    while True:
        try:
            return psycopg.connect(url, connect_timeout=5).close()
        except psycopg.OperationalError as error:
            if time.monotonic() >= end:
                known = {"password authentication failed": "wrong user name or password", "does not exist": "no such database or account",
                         "too many connections": "too many connections"}
                why = next((words for text, words in known.items() if text in str(error)), "no connection")
                raise Stop(f"Could not sign in to the database with {name}: {why}.") from None
        time.sleep(1)


def prepare(env: dict) -> dict:
    """Return the environment for the web server."""
    admin, password = env.pop("ADMIN_DATABASE_URL", ""), env.pop("READER_PASSWORD", "")
    seconds = float(env.get("DB_WAIT_SECONDS") or 120)
    if admin:
        if not password or password == conninfo_to_dict(admin).get("password"):
            raise Stop("Set READER_PASSWORD to a new long password. It must not be the owner's password.")
        env["DATABASE_URL"] = reader_url(admin, password)
        wait_for(admin, "ADMIN_DATABASE_URL", seconds)
        try:
            print("Database: made the demo data." if setup(admin, password, keep=True) else "Database: already set up.", flush=True)
        except NotOurs:
            raise Stop("The database already has a schema called chat or private that this app didn't make. "
                       "Nothing was changed. Use an empty database.") from None
        except psycopg.errors.InsufficientPrivilege as error:
            raise Stop(f"The account in ADMIN_DATABASE_URL is not allowed to prepare the database ({error.diag.message_primary}). "
                       "Nothing was changed. The app never runs with the owner's account instead.") from None
    elif not env.get("DATABASE_URL"):
        raise Stop("Set ADMIN_DATABASE_URL and READER_PASSWORD, or only DATABASE_URL.")
    wait_for(env["DATABASE_URL"], "the read-only account", 15 if admin else seconds)
    check_reader(env["DATABASE_URL"])
    print("Database: the app's account can't change data or see hidden data.", flush=True)
    return env


def main() -> None:
    try:
        env = prepare(dict(os.environ))
    except (Stop, TooStrong) as error:
        sys.exit(f"Not starting. {error}")
    except psycopg.Error as error:
        if isinstance(error, psycopg.ProgrammingError) and not error.sqlstate:
            sys.exit("Not starting. The database address is not written correctly.")
        sys.exit(f"Not starting. Database problem: {type(error).__name__} {error.diag.message_primary or ''}")
    # exec replaces this process, so the owner's address is gone from memory and from the environment.
    os.execvpe(sys.executable, [sys.executable, "-m", "uvicorn", "--factory", "app.main:create_app",
                                "--host", "0.0.0.0", "--port", env.get("PORT") or "7860"], env)


if __name__ == "__main__":
    main()
