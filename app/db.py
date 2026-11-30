import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone

from .config import settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS notebooks(
  id TEXT PRIMARY KEY, owner_id TEXT NOT NULL, name TEXT NOT NULL, created_at TEXT);
CREATE TABLE IF NOT EXISTS sources(
  id TEXT PRIMARY KEY, notebook_id TEXT NOT NULL, owner_id TEXT NOT NULL,
  name TEXT NOT NULL, kind TEXT, sha256 TEXT, status TEXT, error TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS chunks(
  id TEXT PRIMARY KEY, source_id TEXT NOT NULL, notebook_id TEXT NOT NULL,
  owner_id TEXT NOT NULL, source_name TEXT, page INTEGER, idx INTEGER, text TEXT);
CREATE INDEX IF NOT EXISTS ix_chunks_nb ON chunks(notebook_id);
CREATE TABLE IF NOT EXISTS messages(
  id INTEGER PRIMARY KEY AUTOINCREMENT, notebook_id TEXT, owner_id TEXT,
  role TEXT, content TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS llm_connections(
  id TEXT PRIMARY KEY, owner_id TEXT NOT NULL, provider TEXT NOT NULL, label TEXT,
  api_key_enc TEXT NOT NULL, key_hint TEXT, base_url TEXT, models_json TEXT, created_at TEXT);
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_id() -> str:
    return str(uuid.uuid4())  # canonical form; Qdrant rewrites bare hex ids


def _path() -> str:
    return str(settings.data_dir / "meta.db")


@contextmanager
def conn():
    c = sqlite3.connect(_path())
    c.row_factory = sqlite3.Row
    try:
        yield c
        c.commit()
    finally:
        c.close()


def init_db():
    with conn() as c:
        c.executescript(SCHEMA)
