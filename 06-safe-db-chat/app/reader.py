"""Proves that the account the app uses is weak: it can't change anything or see hidden data."""
import psycopg

# What an account could do that ours must not. Each line is true if this account can do it.
POWERS = """
SELECT array_remove(ARRAY[
  CASE WHEN rolsuper OR rolcreaterole OR rolcreatedb OR rolreplication OR rolbypassrls THEN 'manage the server' END,
  CASE WHEN EXISTS (SELECT FROM pg_auth_members WHERE member = me.oid) THEN 'act as another account' END,
  CASE WHEN EXISTS (SELECT FROM pg_shdepend WHERE refclassid = 'pg_authid'::regclass AND refobjid = me.oid AND deptype = 'o')
    THEN 'control things it owns' END,
  CASE WHEN has_database_privilege(current_database(), 'CREATE') OR EXISTS (SELECT FROM pg_namespace
    WHERE nspname !~ '^pg_(toast|temp)' AND has_schema_privilege(oid, 'CREATE')) THEN 'create tables' END,
  CASE WHEN EXISTS (SELECT FROM things WHERE has_table_privilege(oid, 'INSERT, UPDATE, DELETE, TRUNCATE, REFERENCES, TRIGGER')
    OR has_any_column_privilege(oid, 'INSERT, UPDATE, REFERENCES')) THEN 'change data' END,
  CASE WHEN EXISTS (SELECT FROM things WHERE schema <> 'chat' AND (kind IN ('r', 'p', 'm', 'f') OR schema = 'private')
    AND has_schema_privilege(schema, 'USAGE') AND has_any_column_privilege(oid, 'SELECT')) THEN 'read hidden data' END], NULL)
FROM pg_roles me WHERE rolname = current_user"""
THINGS = """WITH things AS MATERIALIZED (SELECT c.oid, c.relkind AS kind, n.nspname AS schema FROM pg_class c
  JOIN pg_namespace n ON n.oid = c.relnamespace WHERE c.relkind IN ('r', 'p', 'v', 'm', 'f')
  AND n.nspname NOT IN ('pg_catalog', 'information_schema') AND n.nspname !~ '^pg_(toast|temp)')"""
# The list above could have a gap, so really try the worst things too. Every one must be refused.
TRIES = {"read phone numbers": ("SELECT phone FROM private.customers LIMIT 1", "SELECT phone FROM chat.customers LIMIT 1"),
         "read staff notes": ("SELECT note FROM private.staff_notes LIMIT 1",),
         "change data": ("UPDATE private.loans SET amount = 0 WHERE false", "DELETE FROM chat.loans WHERE false",
                         "INSERT INTO private.staff_notes VALUES (0, 'test')", "DROP VIEW chat.loans"),
         "create tables": ("CREATE TABLE chat.test_table()", "CREATE TABLE public.test_table()")}
REFUSED = (psycopg.errors.InsufficientPrivilege, psycopg.errors.UndefinedTable, psycopg.errors.UndefinedColumn,
           psycopg.errors.InvalidSchemaName)


class TooStrong(RuntimeError):
    """The message lists what the account can do, never its address or password."""


def check_reader(database: str) -> None:
    """Raise TooStrong unless this account is harmless. Nothing is kept: every try is undone."""
    # Read-only mode is switched off here, because the account must be harmless without its help.
    with psycopg.connect(database, connect_timeout=10, options="-c default_transaction_read_only=off -c statement_timeout=10000") as db:
        can = set(db.execute(THINGS + POWERS).fetchone()[0])
        if not can:         # don't even try with an account that is known to be strong
            for power, queries in TRIES.items():
                for query in queries:
                    try:
                        db.execute(query)
                        can.add(power)
                    except REFUSED:
                        pass
                    db.rollback()
    if can:
        raise TooStrong(f"This database account can {', '.join(sorted(can))}. The app only runs with the read-only account chat_reader.")
