import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

from .config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS datasets(
  id TEXT PRIMARY KEY, filename TEXT, path TEXT, size_bytes INTEGER, meta TEXT, created_at REAL);
CREATE TABLE IF NOT EXISTS jobs(
  id TEXT PRIMARY KEY, dataset_id TEXT, project_name TEXT, objective TEXT, target TEXT,
  task_type TEXT, status TEXT, error TEXT, steps TEXT, models TEXT DEFAULT '[]',
  retries INTEGER DEFAULT 0, result TEXT, report_path TEXT, created_at REAL, updated_at REAL);
CREATE TABLE IF NOT EXISTS events(
  id INTEGER PRIMARY KEY AUTOINCREMENT, job_id TEXT, event TEXT, data TEXT);
CREATE INDEX IF NOT EXISTS ix_events ON events(job_id, id);
"""


@contextmanager
def conn():
    c = sqlite3.connect(DB_PATH, timeout=30)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA journal_mode=DELETE")  # WAL breaks on Windows/Docker bind mounts ("disk I/O error")
    try:
        yield c
        c.commit()
    finally:
        c.close()


def init():
    with conn() as c:
        c.executescript(SCHEMA)


def one(sql, args=()):
    with conn() as c:
        return c.execute(sql, args).fetchone()


def all_(sql, args=()):
    with conn() as c:
        return c.execute(sql, args).fetchall()


def run(sql, args=()):
    with conn() as c:
        return c.execute(sql, args).lastrowid


def jload(s, default=None):
    try:
        return json.loads(s) if s else default
    except (TypeError, ValueError):
        return default


def iso(ts):
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat() if ts else None
