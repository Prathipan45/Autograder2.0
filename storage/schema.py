"""
storage/schema.py
==================
Responsibility: DDL — table creation and schema migrations only.
No data read/write logic lives here.

Schema version: 2
  v1 → v2 added: grading_confidence, points_partially_covered,
                  marks_breakdown, ocr_quality, avg_confidence, pass_status
"""

from __future__ import annotations

import sqlite3

from config.settings import DB
from storage.connection import connect, retry_on_lock
from utils.logger import get_logger

log = get_logger(__name__)

CURRENT_VERSION = DB.schema_ver


@retry_on_lock
def init(db_path: str = DB.path) -> None:
    """
    Create all tables and indexes; run pending migrations.
    Safe to call repeatedly (idempotent).
    """
    with connect(db_path) as conn:
        _create_tables(conn)
        _create_indexes(conn)
        _migrate(conn)
        conn.execute(
            "INSERT OR REPLACE INTO schema_meta VALUES ('version', ?)",
            (str(CURRENT_VERSION),),
        )
    log.info("Schema initialised (v%d) at '%s'.", CURRENT_VERSION, db_path)


# ─── Table DDL ────────────────────────────────────────────────────────────────

def _create_tables(conn: sqlite3.Connection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS schema_meta (
            key   TEXT PRIMARY KEY,
            value TEXT
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS grading_results (
            id                       INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id               TEXT    NOT NULL,
            question                 TEXT    NOT NULL,
            answer_text              TEXT,
            max_marks                INTEGER,
            marks_awarded            INTEGER,
            grading_confidence       REAL    DEFAULT 0.7,
            key_points               TEXT,
            points_covered           TEXT,
            points_partially_covered TEXT,
            points_missing           TEXT,
            marks_breakdown          TEXT,
            evaluation               TEXT,
            feedback                 TEXT,
            ocr_quality              TEXT,
            timestamp                DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            session_id          TEXT PRIMARY KEY,
            question_paper_name TEXT,
            answer_sheet_name   TEXT,
            total_marks         INTEGER,
            awarded_marks       INTEGER,
            percentage          REAL,
            avg_confidence      REAL,
            pass_status         TEXT,
            created_at          DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)


def _create_indexes(conn: sqlite3.Connection) -> None:
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_results_session "
        "ON grading_results(session_id)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_results_timestamp "
        "ON grading_results(timestamp)"
    )


# ─── Migrations ───────────────────────────────────────────────────────────────

_V2_COLUMNS = {
    "grading_results": [
        ("grading_confidence",       "REAL    DEFAULT 0.7"),
        ("points_partially_covered", "TEXT"),
        ("marks_breakdown",          "TEXT"),
        ("ocr_quality",              "TEXT"),
    ],
    "sessions": [
        ("avg_confidence", "REAL"),
        ("pass_status",    "TEXT"),
    ],
}


def _migrate(conn: sqlite3.Connection) -> None:
    """Add columns introduced in v2 if they are absent (safe ALTER TABLE)."""
    existing_tables = {
        r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    }
    for table, new_cols in _V2_COLUMNS.items():
        if table not in existing_tables:
            continue
        existing_cols = {
            r["name"] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()
        }
        for col_name, col_def in new_cols:
            if col_name not in existing_cols:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_def}")
                log.info("Migration: added %s.%s", table, col_name)
