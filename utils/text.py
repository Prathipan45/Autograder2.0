"""
utils/text.py
=============
Shared text-processing helpers used by knowledge/, grading/, and rag/ packages.
Centralising here prevents duplication and circular imports.
"""

from __future__ import annotations
import re
from typing import List


def clean_whitespace(text: str) -> str:
    """Collapse runs of 3+ newlines to double-newline; strip edges."""
    return re.sub(r'\n{3,}', '\n\n', text).strip()


def extract_marks_from_text(text: str) -> int:
    """
    Detect total marks from question text.

    If multiple sub-questions are found (e.g. 5 questions x 2 marks each),
    their marks are SUMMED to give the correct total.
    If only one mark value is found, that value is returned directly.
    Returns 10 as default when nothing is found.

    Examples:
        "Define X. (2 Marks) Explain Y. (2 Marks)"  -> 4
        "Answer all questions. (10 marks)"           -> 10
        "Q1. Describe Z [16 marks]"                  -> 16
    """
    # --- Priority 1: bracketed marks e.g. (2 Marks) or [5 marks] -----------
    bracketed = re.findall(
        r'[\(\[]\s*(\d{1,3})\s*marks?\s*[\)\]]',
        text,
        re.IGNORECASE,
    )
    if bracketed:
        values = [int(m) for m in bracketed if 1 <= int(m) <= 100]
        if len(values) > 1:
            # Multiple sub-questions — sum them (cap at 100)
            return min(sum(values), 100)
        elif len(values) == 1:
            return values[0]

    # --- Priority 2: "worth N marks" / "carries N marks" -------------------
    labelled = re.search(
        r'(?:for|worth|carries?)\s+(\d{1,3})\s*marks?',
        text, re.IGNORECASE,
    )
    if labelled:
        val = int(labelled.group(1))
        if 1 <= val <= 100:
            return val

    # --- Priority 3: bare "N marks" ----------------------------------------
    bare = re.search(r'(\d{1,3})\s*marks?', text, re.IGNORECASE)
    if bare:
        val = int(bare.group(1))
        if 1 <= val <= 100:
            return val

    # --- Priority 4: standalone "(N)" ---------------------------------------
    standalone = re.search(r'\((\d{1,3})\)', text)
    if standalone:
        val = int(standalone.group(1))
        if 1 <= val <= 100:
            return val

    return 10  # sensible default


def trim_to_budget(text: str, max_chars: int) -> str:
    """
    Trim *text* to *max_chars*, preferring to break at a sentence boundary.
    Appends a truncation notice when cut.
    """
    if len(text) <= max_chars:
        return text
    truncated = text[:max_chars]
    last_sent = max(truncated.rfind('. '), truncated.rfind('.\n'))
    if last_sent > max_chars * 0.6:
        truncated = truncated[:last_sent + 1]
    return truncated + "\n[... truncated for length ...]"


def is_heading(line: str) -> bool:
    """
    Heuristic: a short ALL-CAPS or short Title-Case line is a section heading.
    Used by the semantic chunker.
    """
    stripped = line.strip()
    if not stripped or len(stripped) > 80:
        return False
    if stripped.isupper() and len(stripped.split()) <= 8:
        return True
    if re.match(r'^[A-Z][a-z]+ [A-Z]', stripped) and not stripped.endswith(('.', ':')):
        if len(stripped.split()) <= 6:
            return True
    return False


def jaccard_similarity(a: str, b: str) -> float:
    """Word-level Jaccard similarity between two strings."""
    sa, sb = set(a.lower().split()), set(b.lower().split())
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def fuzzy_deduplicate(lines: List[str], threshold: float = 0.85) -> List[str]:
    """Remove near-duplicate strings by Jaccard similarity."""
    kept: List[str] = []
    for line in lines:
        if all(jaccard_similarity(line, k) < threshold for k in kept):
            kept.append(line)
    return kept
