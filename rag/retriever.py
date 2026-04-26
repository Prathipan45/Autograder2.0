"""
rag/retriever.py
=================
Responsibility: orchestrate multi-query RAG retrieval.

Pipeline:
  1. Clean question (strip marks annotations, numbering).
  2. Expand into multiple search queries.
  3. Query ChromaDB for each variant.
  4. Deduplicate chunks across all query results.
  5. Score chunks by keyword overlap.
  6. Assemble within MAX_CONTEXT_CHARS budget.
  7. Return formatted context string.
"""

from __future__ import annotations

import re
from typing import List, Dict

from config.settings import RAG as RAG_CFG
from knowledge import retrieve as _kb_retrieve, stats as _kb_stats
from utils.text import jaccard_similarity
from utils.logger import get_logger

log = get_logger(__name__)


# ─── Query cleaning & expansion ───────────────────────────────────────────────

def clean_question(question: str) -> str:
    """Remove mark annotations and question numbering."""
    q = re.sub(r'\(\d+\s*marks?\)', '', question, flags=re.IGNORECASE)
    q = re.sub(r'\[\d+\s*marks?\]', '', q, flags=re.IGNORECASE)
    q = re.sub(r'^\s*[QqAa]?\d+[.)]\s*', '', q, flags=re.MULTILINE)
    return ' '.join(q.split()).strip() or question


def expand_query(question: str) -> List[str]:
    """
    Produce up to four search query variants from one question.

    Variants:
      1. Cleaned question.
      2. Keyword-only (content words > 4 chars, stop-words removed).
      3. Imperative re-phrasing  ("explain X" → "X").
      4. Definition query        ("definition of X").
    """
    cleaned = clean_question(question)
    queries = [cleaned]

    # Keyword query
    keywords = [
        w for w in re.findall(r'\b[a-zA-Z]{4,}\b', cleaned)
        if w.lower() not in RAG_CFG.stop_words
    ]
    if keywords:
        queries.append(" ".join(keywords[:8]))

    # Re-phrasing
    rephrase = re.sub(
        r'^(?:explain|describe|discuss|define|what is|state)\s+',
        '', cleaned, flags=re.IGNORECASE,
    ).strip()
    if rephrase and rephrase != cleaned:
        queries.append(rephrase)
        queries.append(f"definition of {rephrase}")

    # Deduplicate preserving order
    seen, unique = set(), []
    for q in queries:
        if q and q not in seen:
            seen.add(q)
            unique.append(q)
    return unique


# ─── Chunk quality helpers ────────────────────────────────────────────────────

def _score_chunk(chunk: str, keywords: List[str]) -> float:
    """Keyword-overlap score in [0, 1]."""
    low = chunk.lower()
    hits = sum(1 for kw in keywords if kw.lower() in low)
    return hits / max(len(keywords), 1)


def _dedup_chunks(chunks: List[str]) -> List[str]:
    """Remove near-duplicate chunks by Jaccard similarity."""
    kept: List[str] = []
    for chunk in chunks:
        if all(jaccard_similarity(chunk, k) < RAG_CFG.jaccard_sim_thresh for k in kept):
            kept.append(chunk)
    return kept


# ─── Main retrieval function ──────────────────────────────────────────────────

def retrieve_context(question: str, top_k: int = RAG_CFG.default_top_k) -> str:
    """
    Retrieve formatted reference context for a question.

    Args:
        question: Exam question text (raw, with marks annotation).
        top_k:    Number of final context chunks to include.

    Returns:
        Formatted string of numbered reference blocks, or a fallback notice.
    """
    kb = _kb_stats()
    if kb["status"] != "ready":
        log.warning("KB not ready (%s) — returning empty context.", kb["status"])
        return "[No reference material available. Evaluation uses LLM general knowledge only.]"

    queries = expand_query(question)
    log.info("RAG: %d query variants for '%s…'", len(queries), question[:60])

    # Collect candidates from all query variants
    all_chunks: List[str] = []
    for q in queries:
        results = _kb_retrieve(q, top_k=top_k)
        all_chunks.extend(c for c in results if not c.startswith("["))

    if not all_chunks:
        return "[No relevant context found in knowledge base.]"

    unique   = _dedup_chunks(all_chunks)
    keywords = re.findall(r'\b[a-zA-Z]{4,}\b', clean_question(question))
    ranked   = sorted(unique, key=lambda c: _score_chunk(c, keywords), reverse=True)

    # Assemble within character budget
    parts, total = [], 0
    for i, chunk in enumerate(ranked[: top_k * 2]):
        entry = f"[Reference {i + 1}]\n{chunk.strip()}"
        if total + len(entry) > RAG_CFG.max_context_chars:
            break
        parts.append(entry)
        total += len(entry)

    context = "\n\n".join(parts)
    log.info("RAG: assembled %d chars from %d unique chunks.", len(context), len(unique))
    return context


def retrieve_multi(questions: List[str], top_k: int = 4) -> Dict[str, str]:
    """Retrieve context for multiple questions; returns {question: context}."""
    return {q: retrieve_context(q, top_k=top_k) for q in questions}
