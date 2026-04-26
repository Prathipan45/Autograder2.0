"""
storage/database.py
====================
Public façade for the storage package.
Re-exports every read/write function and auto-initialises the schema
on first import so callers never need to call init() manually.
"""

from __future__ import annotations

from storage.schema import init as _init_schema
from storage.writer import save_result, save_session
from storage.reader import (
    get_session_results,
    get_all_sessions,
    get_statistics,
    export_session_json,
    delete_old_sessions,
)

# Auto-initialise on import (idempotent)
_init_schema()

__all__ = [
    "save_result",
    "save_session",
    "get_session_results",
    "get_all_sessions",
    "get_statistics",
    "export_session_json",
    "delete_old_sessions",
]
