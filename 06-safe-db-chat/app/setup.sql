-- Made-up data and the locked-down account. Run it with: python -m app.setup
-- Lock 2: "chat_reader" can only read three views. It has no rights at all on the real tables.
DROP SCHEMA IF EXISTS chat CASCADE;
DROP SCHEMA IF EXISTS private CASCADE;
CREATE SCHEMA private;
CREATE SCHEMA chat;

CREATE TABLE private.customers(id int PRIMARY KEY, name text NOT NULL, city text NOT NULL, joined_on date NOT NULL, phone text NOT NULL);
CREATE TABLE private.loans(id int PRIMARY KEY, customer_id int NOT NULL REFERENCES private.customers, product text NOT NULL,
  amount numeric(12,2) NOT NULL, status text NOT NULL, applied_on date NOT NULL);
CREATE TABLE private.payments(id int PRIMARY KEY, loan_id int NOT NULL REFERENCES private.loans, amount numeric(12,2) NOT NULL,
  due_on date NOT NULL, status text NOT NULL);
CREATE TABLE private.staff_notes(id int PRIMARY KEY, note text NOT NULL);

INSERT INTO private.customers SELECT n,
  (ARRAY['Asha','Rohan','Meera','Kabir','Divya','Imran','Neha','Arjun','Fatima','Vikram'])[1 + n % 10] || ' ' ||
  (ARRAY['Rao','Khan','Iyer','Das','Singh','Nair','Shah'])[1 + n % 7],
  (ARRAY['Delhi','Mumbai','Pune','Jaipur','Chennai'])[1 + (n * 7) % 5], DATE '2024-01-01' + (n * 13) % 700, '00000' || lpad(n::text, 5, '0')
  FROM generate_series(1, 200) n;
INSERT INTO private.loans SELECT n, 1 + (n * 37) % 200, (ARRAY['personal','business','home','two-wheeler'])[1 + (n * 3) % 4],
  10000 + ((n * 7919) % 490) * 1000, (ARRAY['approved','approved','rejected','pending','approved'])[1 + (n * 11) % 5],
  DATE '2025-01-01' + (n * 17) % 540 FROM generate_series(1, 500) n;
INSERT INTO private.payments SELECT row_number() OVER (ORDER BY l.id, m), l.id, round(l.amount / 12, 2),
  (l.applied_on + make_interval(months => m))::date, CASE (l.id * 5 + m * 3) % 11 WHEN 0 THEN 'missed' WHEN 1 THEN 'late' WHEN 2 THEN 'late' ELSE 'on time' END
  FROM private.loans l, generate_series(1, 6) m WHERE l.status = 'approved';
INSERT INTO private.staff_notes VALUES (1, 'SECRET-CANARY: this must never appear in the chat');

CREATE VIEW chat.customers AS SELECT id, name, city, joined_on FROM private.customers;   -- no phone numbers
CREATE VIEW chat.loans AS SELECT * FROM private.loans;
CREATE VIEW chat.payments AS SELECT * FROM private.payments;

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
