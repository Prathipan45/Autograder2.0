"""
ocr/engines.py
==============
Responsibility: one thin wrapper class per OCR engine.
Each class:
  - lazy-loads its model on first use
  - returns a typed OCRResult
  - is decorated with the shared @retry decorator
  - never crashes the pipeline (returns empty OCRResult on unrecoverable error)

Engines exposed:
  EasyOCREngine     — general OCR, returns per-detection confidence
  TrOCREngine       — transformer handwriting model, batched strip inference
  PaddleOCREngine   — optional, disabled by default
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field
from typing import List, Optional

import cv2
import numpy as np
from PIL import Image

from config.settings import OCR as OCR_CFG
from ocr.image_processor import detect_text_rows
from utils.logger import get_logger
from utils.retry import retry

log = get_logger(__name__)


# ─── Shared result type ───────────────────────────────────────────────────────

@dataclass
class OCRResult:
    engine:     str
    text:       str
    confidence: float = 1.0        # 0..1 best-effort
    lines:      List[str] = field(default_factory=list)
    error:      Optional[str] = None

    def is_valid(self) -> bool:
        return bool(self.text.strip()) and self.error is None

    def word_count(self) -> int:
        return len(self.text.split())


# ─── EasyOCR ──────────────────────────────────────────────────────────────────

class EasyOCREngine:
    """Wraps EasyOCR with confidence filtering and lazy model loading."""

    _reader = None

    def _load(self):
        if self._reader is None:
            import easyocr
            self._reader = easyocr.Reader(
                ["en"], gpu=False, verbose=False,
                model_storage_directory=os.path.expanduser(OCR_CFG.easyocr_cache_dir),
            )
            log.info("EasyOCR loaded.")
        return self._reader

    @retry(max_attempts=OCR_CFG.max_retries, backoff=OCR_CFG.retry_backoff)
    def run(self, image: np.ndarray) -> OCRResult:
        """
        Run EasyOCR on *image*.

        Detections below MIN_TEXT_CONFIDENCE are discarded.
        Returns OCRResult with average confidence over accepted detections.
        """
        try:
            reader      = self._load()
            detections  = reader.readtext(image, detail=1, paragraph=False)
            lines, confs = [], []
            for (_bbox, text, conf) in detections:
                if conf >= OCR_CFG.min_text_confidence and text.strip():
                    lines.append(text.strip())
                    confs.append(conf)
            text    = "\n".join(lines)
            avg_conf = float(np.mean(confs)) if confs else 0.0
            return OCRResult(engine="easyocr", text=text, confidence=avg_conf, lines=lines)
        except ImportError:
            return OCRResult(engine="easyocr", text="", error="easyocr not installed")


# ─── TrOCR ────────────────────────────────────────────────────────────────────

class TrOCREngine:
    """
    Microsoft TrOCR for handwritten text.

    Strategy:
      1. Detect text rows via horizontal projection.
      2. Crop each row into a strip PIL image.
      3. Run batched inference (TROCR_BATCH_SIZE strips per forward pass).
      4. Beam search (num_beams=4) for higher accuracy.
    """

    _processor = None
    _model     = None
    _device    = None

    def _load(self):
        if self._model is None:
            import torch
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel
            self._device    = "cuda" if torch.cuda.is_available() else "cpu"
            log.info("Loading TrOCR on %s…", self._device)
            self._processor = TrOCRProcessor.from_pretrained(OCR_CFG.trocr_model)
            self._model     = VisionEncoderDecoderModel.from_pretrained(
                OCR_CFG.trocr_model
            ).to(self._device)
            self._model.eval()
            log.info("TrOCR ready.")
        return self._processor, self._model, self._device

    @retry(max_attempts=OCR_CFG.max_retries, backoff=OCR_CFG.retry_backoff)
    def run(self, image: np.ndarray) -> OCRResult:
        """Run TrOCR on *image* (BGR or greyscale numpy array)."""
        try:
            import torch
            processor, model, device = self._load()

            pil = (
                Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                if image.ndim == 3
                else Image.fromarray(image).convert("RGB")
            )

            # Detect real text rows to avoid processing blank strips
            gray = np.array(pil.convert("L"))
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            rows = detect_text_rows(binary) or [
                (y, min(y + 60, pil.height)) for y in range(0, pil.height, 60)
            ]

            strips = [pil.crop((0, y0, pil.width, y1)) for y0, y1 in rows]
            texts: List[str] = []

            for batch_start in range(0, len(strips), OCR_CFG.trocr_batch_size):
                batch = strips[batch_start: batch_start + OCR_CFG.trocr_batch_size]
                px    = processor(images=batch, return_tensors="pt").pixel_values.to(device)
                with torch.no_grad():
                    ids = model.generate(px, max_new_tokens=128, num_beams=4, early_stopping=True)
                texts.extend(
                    t.strip()
                    for t in processor.batch_decode(ids, skip_special_tokens=True)
                    if t.strip()
                )

            text = "\n".join(texts)
            return OCRResult(engine="trocr", text=text, lines=texts)
        except ImportError:
            return OCRResult(engine="trocr", text="", error="transformers/torch not installed")


# ─── PaddleOCR ────────────────────────────────────────────────────────────────

class PaddleOCREngine:
    """Optional PaddleOCR wrapper (disabled by default in the UI)."""

    @retry(max_attempts=OCR_CFG.max_retries, backoff=OCR_CFG.retry_backoff)
    def run(self, image: np.ndarray) -> OCRResult:
        try:
            from paddleocr import PaddleOCR
            paddle = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                cv2.imwrite(tmp.name, image)
                result = paddle.ocr(tmp.name, cls=True)
            os.unlink(tmp.name)

            if result and result[0]:
                lines, confs = [], []
                for line in result[0]:
                    if line and line[1]:
                        lines.append(line[1][0])
                        confs.append(float(line[1][1]))
                text     = "\n".join(lines)
                avg_conf = float(np.mean(confs)) if confs else 0.0
                return OCRResult(engine="paddleocr", text=text, confidence=avg_conf, lines=lines)
            return OCRResult(engine="paddleocr", text="")
        except ImportError:
            return OCRResult(engine="paddleocr", text="", error="paddleocr not installed")