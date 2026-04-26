"""
storage/reader.py
==================
Responsibility: all SELECT / aggregate queries.
No INSERT / UPDATE / DELETE lives here — those are in writer.py.
"""

from __future__ import annotations

import json
import sqlite3
from typing import List, Dict

from config.settings import DB
from storage.connection import connect, retry_on_lock
from utils.logger import get_logger

log = get_logger(__name__)


def _unpack_row(row: sqlite3.Row) -> dict:
    """Convert a DB Row to a dict, JSON-decoding list fields."""
    d = dict(row)
    for field in (
        "key_points", "points_covered",
        "points_partially_covered", "points_missing",
    ):
        if field in d and isinstance(d[field], str):
            try:
                d[field] = json.loads(d[field])
            except (json.JSONDecodeError, TypeError):
                d[field] = []
    return d


@retry_on_lock
def get_session_results(session_id: str, db_path: str = DB.path) -> List[dict]:
    """Return all grading results for *session_id*, ordered by insertion."""
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM grading_results WHERE session_id=? ORDER BY id",
            (session_id,),
        ).fetchall()
    return [_unpack_row(r) for r in rows]


@retry_on_lock
def get_all_sessions(db_path: str = DB.path) -> List[dict]:
    """Return all session summary rows, newest first."""
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM sessions ORDER BY created_at DESC"
        ).fetchall()
    return [dict(r) for r in rows]


@retry_on_lock
def get_statistics(db_path: str = DB.path) -> Dict:
    """Compute aggregate statistics across all stored results."""
    with connect(db_path) as conn:
        total_sessions = conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
        total_evals    = conn.execute("SELECT COUNT(*) FROM grading_results").fetchone()[0]
        avg_pct        = conn.execute(
            "SELECT AVG(percentage)        FROM sessions WHERE total_marks>0"
        ).fetchone()[0] or 0.0
        avg_conf       = conn.execute(
            "SELECT AVG(grading_confidence) FROM grading_results"
        ).fetchone()[0] or 0.0
        pass_count     = conn.execute(
            "SELECT COUNT(*) FROM sessions WHERE pass_status='PASS'"
        ).fetchone()[0]
        sums           = conn.execute(
            "SELECT SUM(marks_awarded), SUM(max_marks) FROM grading_results"
        ).fetchone()

    return {
        "total_sessions":       total_sessions,
        "total_evaluations":    total_evals,
        "avg_percentage":       round(avg_pct,  1),
        "avg_confidence":       round(avg_conf, 3),
        "pass_count":           pass_count,
        "pass_rate":            round(pass_count / max(total_sessions, 1) * 100, 1),
        "total_marks_awarded":  sums[0] or 0,
        "total_marks_possible": sums[1] or 0,
    }


@retry_on_lock
def export_session_json(session_id: str, db_path: str = DB.path) -> str:
    """Return all results for *session_id* as a pretty-printed JSON string."""
    results = get_session_results(session_id, db_path)
    return json.dumps(results, indent=2, default=str)


@retry_on_lock
def delete_old_sessions(days: int = 30, db_path: str = DB.path) -> int:
    """Delete records older than *days* days. Returns the count deleted."""
    with connect(db_path) as conn:
        conn.execute(
            "DELETE FROM grading_results WHERE timestamp < datetime('now', ?)",
            (f"-{days} days",),
        )
        deleted = conn.execute("SELECT changes()").fetchone()[0]
        conn.execute(
            "DELETE FROM sessions WHERE created_at < datetime('now', ?)",
            (f"-{days} days",),
        )
    log.info("Deleted %d old records (>%d days).", deleted, days)
    return deleted
