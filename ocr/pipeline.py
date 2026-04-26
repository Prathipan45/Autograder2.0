"""
ocr/pipeline.py
================
Public façade for the OCR package.
Callers import only from here — they never touch engines, combiner, or
image_processor directly.

Exposes:
    process_question_image(path)         → (question_text, max_marks)
    process_answer_pdf(path, **flags)    → full extracted text string
    clear_page_cache()                   → flush in-session page cache
"""

from __future__ import annotations

import hashlib
import time
import tempfile
import os
from typing import Tuple, List

import cv2
import fitz
import numpy as np

from config.settings import OCR as OCR_CFG
from ocr.image_processor import preprocess_handwritten, preprocess_printed
from ocr.engines import EasyOCREngine, TrOCREngine, PaddleOCREngine, OCRResult
from ocr.combiner import combine
from utils.text import extract_marks_from_text
from utils.logger import get_logger

log = get_logger(__name__)

# ─── Page-level result cache (in-process) ────────────────────────────────────
_PAGE_CACHE: dict = {}

# ─── Lazy engine singletons ──────────────────────────────────────────────────
_easy   = EasyOCREngine()
_trocr  = TrOCREngine()
_paddle = PaddleOCREngine()


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _page_hash(image: np.ndarray) -> str:
    """Fast approximate hash of a page image (subsampled MD5)."""
    return hashlib.md5(image[::8, ::8].tobytes()).hexdigest()


def _pdf_to_images(pdf_path: str, dpi: int = OCR_CFG.pdf_render_dpi) -> List[np.ndarray]:
    """Render every PDF page to a BGR numpy array at *dpi*."""
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    doc    = fitz.open(pdf_path)
    zoom   = dpi / 72
    mat    = fitz.Matrix(zoom, zoom)
    images = []
    for page in doc:
        pix = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, 3)
        images.append(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
    doc.close()
    log.info("Rendered PDF → %d pages at %d DPI.", len(images), dpi)
    return images


def _run_engines(
    image: np.ndarray,
    preprocessed: np.ndarray,
    use_easyocr: bool,
    use_trocr: bool,
    use_paddleocr: bool,
) -> List[OCRResult]:
    """Run the selected OCR engines and collect results."""
    results = []
    if use_easyocr:
        log.info("  → EasyOCR")
        results.append(_easy.run(preprocessed))
    if use_trocr:
        log.info("  → TrOCR")
        results.append(_trocr.run(image))          # TrOCR prefers original colours
    if use_paddleocr:
        log.info("  → PaddleOCR")
        results.append(_paddle.run(preprocessed))
    return results


# ─── Public API ───────────────────────────────────────────────────────────────

def process_question_image(image_path: str) -> Tuple[str, int]:
    """
    STEP 2 — Extract question text and max marks from a printed question-paper image.

    Args:
        image_path: Path to JPG / PNG question paper.

    Returns:
        (question_text, max_marks)
    """
    log.info("Processing question paper: %s", image_path)
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")

    preprocessed = preprocess_printed(image)
    result       = _easy.run(preprocessed)

    if not result.is_valid():
        log.warning("EasyOCR returned empty result for question paper.")
        question_text = "[Could not extract question text — check image quality]"
    else:
        question_text = result.text

    max_marks = extract_marks_from_text(question_text)
    log.info("Question extracted (%d chars), max_marks=%d", len(question_text), max_marks)
    return question_text, max_marks


def process_answer_pdf(
    pdf_path: str,
    use_easyocr: bool   = True,
    use_trocr: bool     = True,
    use_paddleocr: bool = False,
    combine_method: str = "confidence_weighted",
) -> str:
    """
    STEP 3 — Convert a handwritten answer-sheet PDF to plain text.

    Pipeline per page:
      1. Cache lookup (skip if already processed this session).
      2. Preprocess image.
      3. Run selected OCR engines.
      4. Combine engine outputs.

    Args:
        pdf_path:       Path to the answer-sheet PDF.
        use_easyocr:    Enable EasyOCR.
        use_trocr:      Enable TrOCR (best for cursive).
        use_paddleocr:  Enable PaddleOCR (optional, heavy).
        combine_method: 'confidence_weighted' | 'smart_merge' | 'vote'.

    Returns:
        Full extracted text with page separators.
    """
    log.info("Processing answer sheet: %s", pdf_path)
    t0     = time.time()
    pages  = _pdf_to_images(pdf_path)
    texts  = []

    for page_num, image in enumerate(pages):
        pt0       = time.time()
        cache_key = _page_hash(image)

        if cache_key in _PAGE_CACHE:
            log.info("Page %d: cache hit.", page_num + 1)
            texts.append(f"--- Page {page_num + 1} ---\n{_PAGE_CACHE[cache_key]}")
            continue

        log.info("Page %d/%d:", page_num + 1, len(pages))
        preprocessed   = preprocess_handwritten(image)
        engine_results = _run_engines(image, preprocessed,
                                      use_easyocr, use_trocr, use_paddleocr)
        page_text      = combine(engine_results, method=combine_method)

        _PAGE_CACHE[cache_key] = page_text
        texts.append(f"--- Page {page_num + 1} ---\n{page_text}")
        log.info("  Page %d done in %.1fs.", page_num + 1, time.time() - pt0)

    full_text = "\n\n".join(texts)
    log.info("Answer sheet complete: %d chars in %.1fs.",
             len(full_text), time.time() - t0)
    return full_text


def clear_page_cache() -> None:
    """Flush the in-process page cache between different answer-sheet uploads."""
    _PAGE_CACHE.clear()
    log.info("OCR page cache cleared.")
