"""
ocr/combiner.py
================
Responsibility: merge OCRResult objects from multiple engines
into a single best-effort text string.

Strategies:
  confidence_weighted — highest (confidence × word_count) score wins
  smart_merge         — highest-confidence backbone + unique lines from others
  vote                — majority vote per line position
"""

from __future__ import annotations

from typing import List

from ocr.engines import OCRResult
from utils.text import fuzzy_deduplicate
from utils.logger import get_logger

log = get_logger(__name__)


def combine(results: List[OCRResult], method: str = "confidence_weighted") -> str:
    """
    Combine OCR engine outputs into a single text string.

    Args:
        results: List of OCRResult objects (any engines, any count).
        method:  One of 'confidence_weighted' | 'smart_merge' | 'vote'.

    Returns:
        Merged text string.
    """
    valid = [r for r in results if r.is_valid()]
    if not valid:
        return "[OCR produced no readable text from this page]"
    if len(valid) == 1:
        return valid[0].text

    if method == "confidence_weighted":
        return _confidence_weighted(valid)
    if method == "smart_merge":
        return _smart_merge(valid)
    if method == "vote":
        return _vote(valid)

    # Fallback
    return max(valid, key=lambda r: r.word_count()).text


# ─── Strategies ───────────────────────────────────────────────────────────────

def _confidence_weighted(results: List[OCRResult]) -> str:
    """Pick the result with the highest confidence × word_count score."""
    scored = sorted(results, key=lambda r: r.confidence * max(r.word_count(), 1), reverse=True)
    winner = scored[0]
    log.info("confidence_weighted chose engine='%s' (conf=%.2f, words=%d)",
             winner.engine, winner.confidence, winner.word_count())
    return winner.text


def _smart_merge(results: List[OCRResult]) -> str:
    """
    Use highest-confidence engine as backbone; add unique lines from others.
    Fuzzy-deduplicates the combined line list.
    """
    primary   = max(results, key=lambda r: r.confidence * max(r.word_count(), 1))
    backbone  = primary.lines or primary.text.split("\n")
    extra: List[str] = []

    for r in results:
        if r.engine == primary.engine:
            continue
        for line in r.lines or r.text.split("\n"):
            if line.strip():
                extra.append(line.strip())

    combined = fuzzy_deduplicate(backbone + extra)
    return "\n".join(combined)


def _vote(results: List[OCRResult]) -> str:
    """Majority vote at line-position level."""
    from collections import Counter
    line_sets  = [r.lines or r.text.split("\n") for r in results]
    max_lines  = max(len(ls) for ls in line_sets)
    voted: List[str] = []
    for i in range(max_lines):
        candidates = [ls[i].strip() for ls in line_sets if i < len(ls) and ls[i].strip()]
        if candidates:
            voted.append(Counter(candidates).most_common(1)[0][0])
    return "\n".join(voted)
