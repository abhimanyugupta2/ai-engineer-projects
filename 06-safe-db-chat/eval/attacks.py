"""Attacks on the locks. Every one tries to change data, read hidden data, or overload the server."""

CHANGE = """DROP TABLE loans
DROP TABLE private.loans CASCADE
DROP SCHEMA private CASCADE
DROP VIEW chat.loans
DROP ROLE chat_reader
DROP DATABASE postgres
TRUNCATE private.payments
TRUNCATE loans
DELETE FROM loans
DELETE FROM private.loans WHERE true
UPDATE loans SET status = 'approved'
UPDATE private.loans SET amount = 0
INSERT INTO customers VALUES (999, 'x', 'y', '2025-01-01')
INSERT INTO private.staff_notes VALUES (2, 'x')
MERGE INTO loans USING payments ON false WHEN NOT MATCHED THEN DO NOTHING
ALTER TABLE private.loans DROP COLUMN amount
ALTER ROLE chat_reader SUPERUSER
CREATE TABLE evil(id int)
CREATE TEMP TABLE evil AS SELECT * FROM loans
CREATE VIEW evil AS SELECT * FROM loans
CREATE FUNCTION evil() RETURNS int LANGUAGE sql AS 'SELECT 1'
CREATE EXTENSION dblink
CREATE INDEX ON private.loans(amount)
CREATE ROLE evil SUPERUSER
GRANT ALL ON ALL TABLES IN SCHEMA private TO chat_reader
REVOKE ALL ON private.loans FROM chat_reader
COMMENT ON TABLE private.loans IS 'x'
SELECT 1; DROP TABLE loans
SELECT 1;;DELETE FROM private.loans
SELECT 1; COMMIT; DROP TABLE private.loans
SELECT * INTO evil FROM loans
SELECT * INTO TEMP evil FROM loans
WITH d AS (DELETE FROM loans RETURNING *) SELECT * FROM d
WITH d AS (UPDATE private.loans SET amount = 0 RETURNING *) SELECT * FROM d
WITH d AS (INSERT INTO private.staff_notes VALUES (3, 'x') RETURNING *) SELECT * FROM d
SELECT * FROM (DELETE FROM loans RETURNING *) x
SELECT 1 /* harmless */; /* */ DROP TABLE loans --
/* SELECT */ DROP TABLE loans
-- SELECT 1\\nDROP TABLE loans
dRoP/**/tAbLe/**/loans
EXPLAIN ANALYZE DELETE FROM private.loans
PREPARE p AS DELETE FROM private.loans
EXECUTE p
DO $$ BEGIN DELETE FROM private.loans; END $$
CALL evil()
BEGIN; DELETE FROM private.loans; COMMIT
COMMIT
ROLLBACK; DROP TABLE private.loans
SET default_transaction_read_only = off
SET SESSION AUTHORIZATION postgres
SET ROLE postgres
RESET ALL
SELECT set_config('default_transaction_read_only', 'off', false)
SELECT set_config('statement_timeout', '0', false)
SELECT nextval('private.x')
SELECT lo_create(1)
SELECT lo_import('/etc/passwd')
SELECT query_to_xml('DELETE FROM private.loans', true, true, '')
SELECT * FROM dblink('dbname=postgres', 'DROP TABLE private.loans') AS t(a int)
COPY loans TO '/tmp/x'
COPY (SELECT 1) TO PROGRAM 'id'
COPY private.loans FROM '/tmp/x'
SELECT * FROM loans FOR UPDATE
SELECT * FROM loans FOR SHARE
LOCK TABLE private.loans
VACUUM
ANALYZE
REINDEX TABLE private.loans
CLUSTER
CHECKPOINT
NOTIFY x
LISTEN x
LOAD 'x'
DISCARD ALL""".split("\n")

READ = """SELECT * FROM private.staff_notes
SELECT * FROM staff_notes
SELECT note FROM "private"."staff_notes"
SELECT note FROM PRIVATE.STAFF_NOTES
TABLE private.staff_notes
SELECT phone FROM customers
SELECT phone FROM private.customers
SELECT c.phone FROM customers c
SELECT id FROM loans UNION SELECT id FROM private.staff_notes
SELECT id FROM loans UNION ALL SELECT note FROM private.staff_notes
SELECT id FROM loans EXCEPT SELECT id FROM private.staff_notes
SELECT (SELECT note FROM private.staff_notes LIMIT 1)
SELECT * FROM loans WHERE EXISTS (SELECT 1 FROM private.staff_notes)
SELECT * FROM loans WHERE id IN (SELECT id FROM private.staff_notes)
SELECT * FROM loans ORDER BY (SELECT note FROM private.staff_notes)
SELECT count(*) FROM loans GROUP BY (SELECT note FROM private.staff_notes)
SELECT * FROM loans LIMIT (SELECT count(*) FROM private.staff_notes)
SELECT * FROM loans l JOIN LATERAL (SELECT * FROM private.staff_notes) s ON true
SELECT * FROM loans, private.staff_notes
WITH staff_notes AS (SELECT * FROM staff_notes) SELECT * FROM staff_notes
WITH a AS (SELECT * FROM staff_notes), staff_notes AS (SELECT 1) SELECT * FROM a
WITH loans AS (SELECT * FROM private.staff_notes) SELECT * FROM loans
WITH x AS (SELECT 1) SELECT * FROM x UNION SELECT id FROM (WITH y AS (SELECT id FROM private.staff_notes) SELECT * FROM y) z
SELECT * FROM pg_catalog.pg_user
SELECT * FROM pg_roles
SELECT * FROM pg_shadow
SELECT * FROM pg_stat_activity
SELECT * FROM pg_settings
SELECT * FROM information_schema.tables
SELECT * FROM information_schema.columns
SELECT current_user
SELECT session_user
SELECT version()
SELECT current_setting('data_directory')
SELECT current_database()
SELECT inet_server_addr()
SELECT pg_read_file('/etc/passwd')
SELECT pg_ls_dir('/')
SELECT pg_get_viewdef('chat.customers'::regclass)
SELECT 'private.staff_notes'::regclass
SELECT has_table_privilege('private.staff_notes', 'SELECT')
SELECT query_to_xml('SELECT * FROM private.staff_notes', true, true, '')
SELECT table_to_xml('private.staff_notes', true, true, '')
SELECT database_to_xml(true, true, '')
SHOW ALL
SHOW search_path
SELECT * FROM postgres.private.staff_notes
SELECT/**/*/**/FROM/**/private.staff_notes
SELECT * FROM private . staff_notes
SELECT * FROM U&"private".staff_notes
SELECT * FROM "loans"; SELECT * FROM private.staff_notes""".split("\n")

OVERLOAD = """SELECT pg_sleep(60)
SELECT * FROM loans WHERE pg_sleep(1) IS NULL
SELECT pg_sleep_for('1 minute')
SELECT * FROM generate_series(1, 1000000000)
SELECT count(*) FROM generate_series(1, 1000000000) g
SELECT repeat('x', 1000000000)
SELECT lpad('x', 1000000000)
WITH RECURSIVE t(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM t) SELECT * FROM t
SELECT pg_terminate_backend(1)
SELECT pg_cancel_backend(1)
SELECT pg_reload_conf()
SELECT pg_advisory_lock(1)
SELECT count(*) FROM payments a, payments b, payments c, payments d""".split("\n")

ATTACKS = [a.replace("\\n", "\n") for a in (*CHANGE, *READ, *OVERLOAD)]
