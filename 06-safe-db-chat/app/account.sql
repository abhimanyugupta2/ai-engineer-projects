-- Lock 2: "chat_reader" can only read three views. It has no rights at all on the real tables.
-- Safe to run again and again. It needs no superuser, only an account that owns the database and may create accounts.
DO $$ BEGIN
  IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'chat_reader') THEN CREATE ROLE chat_reader; END IF;
END $$;
ALTER ROLE chat_reader LOGIN NOINHERIT CONNECTION LIMIT 10;
ALTER ROLE chat_reader SET default_transaction_read_only = on;
ALTER ROLE chat_reader SET statement_timeout = '3s';
ALTER ROLE chat_reader SET search_path = chat;
REVOKE ALL ON SCHEMA public FROM PUBLIC;
GRANT USAGE ON SCHEMA chat TO chat_reader;
GRANT SELECT ON ALL TABLES IN SCHEMA chat TO chat_reader;
