"""
ocr/image_processor.py
=======================
Responsibility: ALL OpenCV image preprocessing before OCR engines run.

Public functions:
    preprocess_for_ocr(image_path)       -> np.ndarray  (binary image)
    slice_into_lines(binary_img)         -> list of np.ndarray
    run_trocr_on_lines(image_path, ...)  -> str
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image
from utils.logger import get_logger

log = get_logger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — Full-page preprocessing
# ══════════════════════════════════════════════════════════════════════════════

def preprocess_for_ocr(image_path: str) -> np.ndarray:
    """
    Strong preprocessing pipeline for handwritten exam papers.

    Steps applied:
      1. Upscale if too small (TrOCR needs >= 1000px height for good results)
      2. Grayscale conversion
      3. Shadow / uneven-lighting removal via morphological background subtraction
      4. CLAHE contrast enhancement
      5. Fast non-local means denoising
      6. Deskew (correct page tilt up to ~10 degrees)
      7. Adaptive Gaussian threshold  (best for uneven exam-paper lighting)
      8. Morphological open  (remove isolated noise dots)

    Returns:
        Binary np.ndarray (white background, black text), same resolution
        as the upscaled input.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    # ── 1. Upscale small images ───────────────────────────────────────────
    h, w = img.shape[:2]
    if h < 1000:
        scale = 1000 / h
        img = cv2.resize(
            img, (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_CUBIC,
        )
        log.debug("Upscaled image %.1fx to %dx%d", scale, int(w*scale), 1000)

    # ── 2. Grayscale ──────────────────────────────────────────────────────
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # ── 3. Shadow removal ─────────────────────────────────────────────────
    # Dilate to get background estimate, then subtract
    kernel_bg = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
    bg = cv2.morphologyEx(gray, cv2.MORPH_DILATE, kernel_bg)
    diff = cv2.absdiff(gray, bg)
    shadow_removed = 255 - diff
    # Normalize to full 0-255 range
    shadow_removed = cv2.normalize(
        shadow_removed, None, 0, 255, cv2.NORM_MINMAX
    ).astype(np.uint8)

    # ── 4. CLAHE contrast enhancement ────────────────────────────────────
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(shadow_removed)

    # ── 5. Denoise ────────────────────────────────────────────────────────
    denoised = cv2.fastNlMeansDenoising(enhanced, h=12, templateWindowSize=7,
                                         searchWindowSize=21)

    # ── 6. Deskew ─────────────────────────────────────────────────────────
    denoised = _deskew(denoised)

    # ── 7. Adaptive threshold ─────────────────────────────────────────────
    binary = cv2.adaptiveThreshold(
        denoised, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=31,
        C=10,
    )

    # ── 8. Morphological cleanup ──────────────────────────────────────────
    kernel_clean = np.ones((2, 2), np.uint8)
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_clean)

    log.debug("Preprocessing complete: output shape %s", cleaned.shape)
    return cleaned


def _deskew(gray: np.ndarray, max_angle: float = 10.0) -> np.ndarray:
    """
    Detect and correct page skew up to *max_angle* degrees.
    Skips correction if the detected angle is negligible (< 0.3 deg).
    """
    # Find dark pixels
    dark_pixels = np.column_stack(np.where(gray < 128))
    if len(dark_pixels) < 200:
        return gray  # not enough text to estimate angle

    angle = cv2.minAreaRect(dark_pixels)[-1]

    # cv2.minAreaRect returns angles in (-90, 0]
    if angle < -45:
        angle = 90 + angle

    if abs(angle) < 0.3 or abs(angle) > max_angle:
        return gray  # skip if tiny or implausibly large

    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    deskewed = cv2.warpAffine(
        gray, M, (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    log.debug("Deskewed by %.2f degrees", angle)
    return deskewed


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — Slice page into individual text lines
# ══════════════════════════════════════════════════════════════════════════════

def slice_into_lines(
    binary_img: np.ndarray,
    min_line_height: int = 18,
    padding: int = 4,
) -> list[np.ndarray]:
    """
    Split a binarised page image into individual line images using a
    horizontal projection profile.

    TrOCR was designed for single-line input — passing full pages gives
    poor results. This function is the single biggest accuracy improvement.

    Args:
        binary_img:      White-background binary image from preprocess_for_ocr().
        min_line_height: Lines shorter than this (px) are discarded as noise.
        padding:         Extra rows added above/below each detected line.

    Returns:
        List of line images (np.ndarray), top-to-bottom order.
    """
    # Count dark pixels per row
    row_sums = np.sum(binary_img < 128, axis=1)

    lines: list[np.ndarray] = []
    in_line = False
    y_start = 0

    for y, count in enumerate(row_sums):
        if not in_line and count > 5:          # entering text region
            in_line = True
            y_start = max(0, y - padding)
        elif in_line and count <= 2:           # leaving text region
            in_line = False
            y_end = min(binary_img.shape[0], y + padding)
            height = y_end - y_start
            if height >= min_line_height:
                lines.append(binary_img[y_start:y_end, :])

    # Handle last line that reaches image bottom
    if in_line:
        y_end = binary_img.shape[0]
        if (y_end - y_start) >= min_line_height:
            lines.append(binary_img[y_start:y_end, :])

    log.info("Sliced %d text lines from page", len(lines))
    return lines


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — Run TrOCR line-by-line
# ══════════════════════════════════════════════════════════════════════════════

def run_trocr_on_lines(
    image_path: str,
    processor,
    model,
    device,
    min_confidence_chars: int = 2,
) -> str:
    """
    Preprocess an image, slice it into lines, run TrOCR on each line,
    and return the joined text.

    Args:
        image_path:            Path to the input image.
        processor:             TrOCRProcessor instance.
        model:                 VisionEncoderDecoderModel instance.
        device:                torch.device ("cuda" or "cpu").
        min_confidence_chars:  Discard lines with fewer output chars than this.

    Returns:
        Full OCR text with lines joined by newline characters.
    """
    import torch

    preprocessed = preprocess_for_ocr(image_path)
    lines = slice_into_lines(preprocessed)

    if not lines:
        log.warning("No lines detected — falling back to full-image OCR")
        lines = [preprocessed]

    results: list[str] = []

    for i, line_img in enumerate(lines):
        try:
            # Convert to RGB PIL image (TrOCR expects RGB)
            pil_img = Image.fromarray(line_img).convert("RGB")

            pixel_values = processor(
                pil_img, return_tensors="pt"
            ).pixel_values.to(device)

            with torch.no_grad():
                generated_ids = model.generate(
                    pixel_values,
                    max_new_tokens=128,
                    num_beams=4,          # beam search for better accuracy
                    early_stopping=True,
                )

            text = processor.batch_decode(
                generated_ids, skip_special_tokens=True
            )[0].strip()

            if len(text) >= min_confidence_chars:
                results.append(text)
                log.debug("Line %d: %s", i, text[:60])

        except Exception as exc:
            log.warning("TrOCR failed on line %d: %s", i, exc)
            continue

    return "\n".join(results)


# ══════════════════════════════════════════════════════════════════════════════
# Utility — crop all lines from a folder (for building training data)
# ══════════════════════════════════════════════════════════════════════════════

def crop_lines_to_folder(input_dir: str, output_dir: str) -> int:
    """
    Auto-crop every page image in *input_dir* into individual line images
    saved in *output_dir*. Use this to quickly build a labelling dataset.

    Returns:
        Total number of line images saved.
    """
    import os
    os.makedirs(output_dir, exist_ok=True)

    idx = 0
    for fname in sorted(os.listdir(input_dir)):
        if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
            continue
        path = os.path.join(input_dir, fname)
        try:
            preprocessed = preprocess_for_ocr(path)
            lines = slice_into_lines(preprocessed)
            for line in lines:
                out_path = os.path.join(output_dir, f"line_{idx:05d}.png")
                cv2.imwrite(out_path, line)
                idx += 1
        except Exception as exc:
            log.warning("Failed to process %s: %s", fname, exc)

    log.info("Cropped %d lines into %s", idx, output_dir)
    print(f"✓ Saved {idx} line images to: {output_dir}")
    return idx
