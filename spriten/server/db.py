"""SQLite storage with a tiny migration runner."""

from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

MIGRATION_1 = """
CREATE TABLE projects (
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  description TEXT NOT NULL DEFAULT '',
  art_style TEXT NOT NULL,
  resolution TEXT NOT NULL,
  view_angle TEXT NOT NULL,
  pixel_perfect TEXT NOT NULL DEFAULT 'auto',
  palette_json TEXT,
  seed INTEGER NOT NULL,
  engine_id TEXT NOT NULL,
  local_only INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE styles (
  project_id TEXT PRIMARY KEY REFERENCES projects(id) ON DELETE CASCADE,
  status TEXT NOT NULL DEFAULT 'pending',
  source TEXT,
  style_bible_json TEXT,
  palette_json TEXT,
  reference_path TEXT,
  materials_json TEXT,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE generations (
  id TEXT PRIMARY KEY,
  project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  kind TEXT NOT NULL DEFAULT 'sprite',
  request_id TEXT UNIQUE,
  prompt TEXT NOT NULL,
  params_json TEXT NOT NULL,
  sprite_id TEXT,
  created_at TEXT NOT NULL
);
CREATE INDEX idx_generations_project ON generations(project_id, created_at);

CREATE TABLE jobs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  generation_id TEXT NOT NULL UNIQUE REFERENCES generations(id) ON DELETE CASCADE,
  status TEXT NOT NULL,
  priority INTEGER NOT NULL DEFAULT 0,
  progress REAL NOT NULL DEFAULT 0,
  stage TEXT NOT NULL DEFAULT '',
  attempts INTEGER NOT NULL DEFAULT 0,
  error_code TEXT,
  error_message TEXT,
  error_hint TEXT,
  created_at TEXT NOT NULL,
  started_at TEXT,
  finished_at TEXT
);
CREATE INDEX idx_jobs_status ON jobs(status, priority DESC, id);

CREATE TABLE sprites (
  id TEXT PRIMARY KEY,
  project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  generation_id TEXT,
  prompt TEXT NOT NULL,
  width INTEGER NOT NULL,
  height INTEGER NOT NULL,
  anchor_x INTEGER NOT NULL,
  anchor_y INTEGER NOT NULL,
  selected_variant_id TEXT,
  palette_json TEXT,
  meta_json TEXT,
  created_at TEXT NOT NULL
);
CREATE INDEX idx_sprites_project ON sprites(project_id, created_at);

CREATE TABLE variants (
  id TEXT PRIMARY KEY,
  sprite_id TEXT NOT NULL REFERENCES sprites(id) ON DELETE CASCADE,
  generation_id TEXT NOT NULL,
  project_id TEXT NOT NULL,
  idx INTEGER NOT NULL,
  path TEXT NOT NULL,
  raw_path TEXT NOT NULL,
  width INTEGER NOT NULL,
  height INTEGER NOT NULL,
  engine TEXT NOT NULL,
  model TEXT,
  palette_json TEXT,
  meta_json TEXT,
  created_at TEXT NOT NULL,
  UNIQUE(sprite_id, idx)
);

CREATE TABLE model_runs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  generation_id TEXT,
  variant_index INTEGER,
  engine TEXT NOT NULL,
  model TEXT,
  session TEXT,
  tokens INTEGER,
  duration_ms INTEGER,
  width INTEGER,
  height INTEGER,
  raw_path TEXT,
  params_json TEXT,
  created_at TEXT NOT NULL
);

CREATE TABLE usage_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts TEXT NOT NULL,
  engine TEXT NOT NULL,
  model TEXT,
  role TEXT NOT NULL DEFAULT 'image',
  project_id TEXT,
  generation_id TEXT,
  images INTEGER NOT NULL DEFAULT 1,
  tokens INTEGER,
  duration_ms INTEGER,
  metered INTEGER NOT NULL DEFAULT 0,
  cost_estimate REAL,
  meta_json TEXT
);
CREATE INDEX idx_usage_ts ON usage_events(ts);

CREATE TABLE files (
  sha256 TEXT PRIMARY KEY,
  rel_path TEXT NOT NULL,
  size INTEGER NOT NULL,
  mime TEXT NOT NULL,
  created_at TEXT NOT NULL
);
"""

MIGRATIONS: list[tuple[int, str]] = [(1, MIGRATION_1)]


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Database:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._init_lock = threading.Lock()

    def _raw_connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 5000")
        return conn

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = self._raw_connect()
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        conn = self._raw_connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

    def query(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        with self.connect() as conn:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]

    def query_one(self, sql: str, params: tuple[Any, ...] = ()) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(sql, params).fetchone()
            return dict(row) if row else None

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> int:
        with self.connect() as conn:
            cur = conn.execute(sql, params)
            conn.commit()
            return cur.lastrowid or 0

    def init(self) -> None:
        with self._init_lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            conn = self._raw_connect()
            try:
                conn.execute("PRAGMA journal_mode = WAL")
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS schema_migrations ("
                    "version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)"
                )
                conn.commit()
                applied = {
                    row["version"]
                    for row in conn.execute("SELECT version FROM schema_migrations").fetchall()
                }
                for version, script in MIGRATIONS:
                    if version in applied:
                        continue
                    conn.execute("BEGIN IMMEDIATE")
                    try:
                        for stmt in script.split(";"):
                            stmt = stmt.strip()
                            if stmt:
                                conn.execute(stmt)
                        conn.execute(
                            "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                            (version, utcnow()),
                        )
                        conn.commit()
                    except BaseException:
                        conn.rollback()
                        raise
            finally:
                conn.close()
