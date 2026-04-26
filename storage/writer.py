"""
storage/writer.py
==================
Responsibility: all INSERT / UPDATE operations on the database.
No SELECT queries live here — those are in reader.py.
"""

from __future__ import annotations

import json

from config.settings import DB
from storage.connection import connect, retry_on_lock
from utils.logger import get_logger

log = get_logger(__name__)


@retry_on_lock
def save_result(
    session_id:        str,
    question:          str,
    answer_text:       str,
    evaluation_result: dict,
    ocr_quality:       str = "ok",
    db_path:           str = DB.path,
) -> int:
    """
    Insert one grading result row.

    Args:
        session_id:        Unique session identifier.
        question:          Exam question text.
        answer_text:       OCR-extracted student answer.
        evaluation_result: Dict returned by grading.grade().
        ocr_quality:       'ok' | 'garbled' | 'too_short'.
        db_path:           Override DB path (useful for tests).

    Returns:
        Auto-incremented row ID.
    """
    with connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO grading_results
                (session_id, question, answer_text, max_marks, marks_awarded,
                 grading_confidence, key_points, points_covered,
                 points_partially_covered, points_missing,
                 marks_breakdown, evaluation, feedback, ocr_quality)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                session_id,
                question,
                answer_text,
                evaluation_result.get("max_marks",    0),
                evaluation_result.get("marks_awarded", 0),
                evaluation_result.get("grading_confidence", 0.7),
                json.dumps(evaluation_result.get("key_points",               [])),
                json.dumps(evaluation_result.get("points_covered",           [])),
                json.dumps(evaluation_result.get("points_partially_covered", [])),
                json.dumps(evaluation_result.get("points_missing",           [])),
                evaluation_result.get("marks_breakdown", ""),
                evaluation_result.get("evaluation",      ""),
                evaluation_result.get("feedback",        ""),
                ocr_quality,
            ),
        )
        row_id = cur.lastrowid

    log.info("Saved result id=%d session=%s", row_id, session_id)
    return row_id


@retry_on_lock
def save_session(
    session_id:          str,
    question_paper_name: str,
    answer_sheet_name:   str,
    total_marks:         int,
    awarded_marks:       int,
    avg_confidence:      float = 0.7,
    pass_threshold:      float = 35.0,
    db_path:             str   = DB.path,
) -> None:
    """
    Insert or replace a session summary row.

    Args:
        pass_threshold: Percentage (0–100) required to pass.
    """
    pct         = (awarded_marks / total_marks * 100) if total_marks > 0 else 0.0
    pass_status = "PASS" if pct >= pass_threshold else "FAIL"

    with connect(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO sessions
                (session_id, question_paper_name, answer_sheet_name,
                 total_marks, awarded_marks, percentage, avg_confidence, pass_status)
            VALUES (?,?,?,?,?,?,?,?)
            """,
            (
                session_id, question_paper_name, answer_sheet_name,
                total_marks, awarded_marks,
                round(pct, 2), round(avg_confidence, 3), pass_status,
            ),
        )

    log.info(
        "Session %s saved: %d/%d (%.1f%%) — %s",
        session_id, awarded_marks, total_marks, pct, pass_status,
    )
