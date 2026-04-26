"""
storage/connection.py
======================
Responsibility: database connection management only.

Provides:
    connect(db_path)    — context-manager yielding a WAL-mode connection
    retry_on_lock       — decorator retrying on SQLite 'database is locked'
"""

from __future__ import annotations

import sqlite3
import time
from contextlib import contextmanager

from config.settings import DB
from utils.logger import get_logger

log = get_logger(__name__)


@contextmanager
def connect(db_path: str = DB.path):
    """
    Open a SQLite connection with:
      - WAL journal mode    (safe concurrent reads/writes)
      - NORMAL synchronous  (crash-safe but faster than FULL)
      - Foreign keys ON
      - Row factory         (rows accessible as dicts)

    Commits on clean exit, rolls back on exception, always closes.
    """
    conn = sqlite3.connect(db_path, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def retry_on_lock(fn):
    """
    Decorator: retry *fn* up to DB.lock_retries times when SQLite raises
    'database is locked' (OperationalError).  Delay grows linearly.
    """
    import functools

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        for attempt in range(DB.lock_retries):
            try:
                return fn(*args, **kwargs)
            except sqlite3.OperationalError as exc:
                if "locked" in str(exc).lower() and attempt < DB.lock_retries - 1:
                    wait = DB.lock_sleep * (attempt + 1)
                    log.warning("DB locked — retry %d/%d in %.1fs",
                                attempt + 1, DB.lock_retries, wait)
                    time.sleep(wait)
                else:
                    raise
    return wrapper
