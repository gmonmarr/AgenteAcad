import hashlib
import logging
import os
import secrets
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

import psycopg
from psycopg.rows import dict_row


DATABASE_URL = os.environ["DATABASE_URL"]


@contextmanager
def connection():
    with psycopg.connect(DATABASE_URL, row_factory=dict_row) as conn:
        yield conn


SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
  id uuid PRIMARY KEY,
  email text NOT NULL UNIQUE,
  password_hash text NOT NULL,
  role text NOT NULL CHECK (role IN ('admin', 'user')),
  cache_generation bigint NOT NULL DEFAULT 0,
  created_at timestamptz NOT NULL DEFAULT now()
);
ALTER TABLE users ADD COLUMN IF NOT EXISTS cache_generation bigint NOT NULL DEFAULT 0;
CREATE TABLE IF NOT EXISTS sessions (
  token_hash text PRIMARY KEY,
  user_id uuid NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  expires_at timestamptz NOT NULL
);
CREATE TABLE IF NOT EXISTS app_settings (
  key text PRIMARY KEY,
  value bigint NOT NULL
);
INSERT INTO app_settings (key, value) VALUES ('corpus_epoch', 1)
ON CONFLICT (key) DO NOTHING;
CREATE TABLE IF NOT EXISTS papers (
  id uuid PRIMARY KEY,
  title text NOT NULL,
  filename text NOT NULL,
  sha256 text NOT NULL,
  status text NOT NULL CHECK (status IN ('processing', 'ready', 'failed')),
  active boolean NOT NULL DEFAULT false,
  page_count integer,
  stage text NOT NULL DEFAULT 'queued',
  progress_pct integer NOT NULL DEFAULT 0,
  processed_chunks integer NOT NULL DEFAULT 0,
  total_chunks integer,
  error text,
  created_at timestamptz NOT NULL DEFAULT now(),
  processed_at timestamptz
);
ALTER TABLE papers ADD COLUMN IF NOT EXISTS stage text NOT NULL DEFAULT 'queued';
ALTER TABLE papers ADD COLUMN IF NOT EXISTS progress_pct integer NOT NULL DEFAULT 0;
ALTER TABLE papers ADD COLUMN IF NOT EXISTS processed_chunks integer NOT NULL DEFAULT 0;
ALTER TABLE papers ADD COLUMN IF NOT EXISTS total_chunks integer;
UPDATE papers SET stage='ready', progress_pct=100 WHERE status='ready' AND progress_pct=0;
UPDATE papers SET stage='failed' WHERE status='failed' AND stage='queued';
CREATE TABLE IF NOT EXISTS chunks (
  id uuid PRIMARY KEY,
  paper_id uuid NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
  page_no integer NOT NULL,
  kind text NOT NULL,
  section text NOT NULL DEFAULT 'Unknown',
  content text NOT NULL,
  image_path text
);
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS section text NOT NULL DEFAULT 'Unknown';
CREATE INDEX IF NOT EXISTS chunks_paper_id_idx ON chunks(paper_id);
CREATE TABLE IF NOT EXISTS conversations (
  id uuid PRIMARY KEY,
  user_id uuid NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  created_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS answers (
  id uuid PRIMARY KEY,
  conversation_id uuid NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
  user_id uuid NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  question text NOT NULL,
  answer text NOT NULL,
  citations jsonb NOT NULL,
  cache_type text NOT NULL CHECK (cache_type IN ('none', 'exact', 'semantic')),
  latency_ms integer NOT NULL,
  input_tokens integer NOT NULL DEFAULT 0,
  output_tokens integer NOT NULL DEFAULT 0,
  feedback smallint CHECK (feedback IN (-1, 1)),
  created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS answers_user_created_idx ON answers(user_id, created_at DESC);
CREATE TABLE IF NOT EXISTS model_usage (
  id bigserial PRIMARY KEY,
  model_name text NOT NULL,
  service text NOT NULL,
  operation text NOT NULL,
  status text NOT NULL DEFAULT 'ok',
  items integer NOT NULL DEFAULT 1,
  latency_ms integer,
  input_tokens integer,
  output_tokens integer,
  answer_id uuid REFERENCES answers(id) ON DELETE CASCADE,
  paper_id uuid REFERENCES papers(id) ON DELETE CASCADE,
  created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS model_usage_created_idx ON model_usage(created_at DESC);
CREATE INDEX IF NOT EXISTS model_usage_answer_idx ON model_usage(answer_id);
CREATE UNIQUE INDEX IF NOT EXISTS model_usage_answer_unique_idx ON model_usage(answer_id) WHERE operation='answer';
INSERT INTO model_usage (model_name,service,operation,status,items,input_tokens,output_tokens,answer_id,created_at)
SELECT 'nemotron-3-nano:4b','ollama','answer','historical',1,a.input_tokens,a.output_tokens,a.id,a.created_at
FROM answers a
WHERE a.input_tokens + a.output_tokens > 0
AND NOT EXISTS (SELECT 1 FROM model_usage m WHERE m.answer_id=a.id AND m.operation='answer')
ON CONFLICT DO NOTHING;
"""


def init_db():
    with connection() as conn:
        conn.execute(SCHEMA)
        admin_email = os.environ["ADMIN_EMAIL"].strip().lower()
        admin_password = os.environ["ADMIN_PASSWORD"]
        if len(admin_password) < 16:
            raise RuntimeError("ADMIN_PASSWORD must have at least 16 characters")
        row = conn.execute("SELECT id FROM users WHERE email = %s", (admin_email,)).fetchone()
        if not row:
            conn.execute(
                "INSERT INTO users (id,email,password_hash,role) VALUES (gen_random_uuid(),%s,%s,'admin')",
                (admin_email, hash_password(admin_password)),
            )


def record_model_events(events: list[dict], answer_id=None, paper_id=None):
    if not events:
        return
    try:
        with connection() as conn:
            with conn.cursor() as cursor:
                cursor.executemany(
                    "INSERT INTO model_usage (model_name,service,operation,status,items,latency_ms,"
                    "input_tokens,output_tokens,answer_id,paper_id) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                    [(event["model"], event["service"], event["operation"], event.get("status", "ok"),
                      event.get("items", 1), event.get("latency_ms"), event.get("input_tokens"),
                      event.get("output_tokens"), answer_id, paper_id) for event in events],
                )
    except psycopg.Error:
        logging.getLogger("paper-usage").exception("Could not save model usage telemetry")


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)
    return f"scrypt$16384$8$1${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        _, n, r, p, salt_hex, digest_hex = stored.split("$")
        digest = hashlib.scrypt(
            password.encode(), salt=bytes.fromhex(salt_hex), n=int(n), r=int(r), p=int(p)
        )
        return secrets.compare_digest(digest, bytes.fromhex(digest_hex))
    except (ValueError, TypeError):
        return False


def new_session(conn, user_id: str) -> str:
    token = secrets.token_urlsafe(32)
    token_hash = hashlib.sha256(token.encode()).hexdigest()
    expires = datetime.now(timezone.utc) + timedelta(days=7)
    conn.execute(
        "INSERT INTO sessions (token_hash,user_id,expires_at) VALUES (%s,%s,%s)",
        (token_hash, user_id, expires),
    )
    return token


def session_user(conn, token: str):
    token_hash = hashlib.sha256(token.encode()).hexdigest()
    return conn.execute(
        "SELECT u.id,u.email,u.role,u.cache_generation FROM sessions s JOIN users u ON u.id=s.user_id "
        "WHERE s.token_hash=%s AND s.expires_at>now()",
        (token_hash,),
    ).fetchone()


def corpus_epoch(conn) -> int:
    row = conn.execute("SELECT value FROM app_settings WHERE key='corpus_epoch'").fetchone()
    return row["value"]


def bump_epoch(conn):
    conn.execute("UPDATE app_settings SET value=value+1 WHERE key='corpus_epoch'")
