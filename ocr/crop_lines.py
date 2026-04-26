"""
ocr/crop_lines.py
==================
Helper script to auto-crop handwritten exam pages into individual line
images and generate a template labels.csv for manual annotation.

USAGE:
    # 1. Put your scanned exam images in:  data/raw_papers/
    # 2. Run:
    python -m ocr.crop_lines

    # 3. Open data/labels.csv and fill in the "text" column for each line
    # 4. Run fine-tuning:
    python -m ocr.finetune_trocr --data_csv data/labels.csv

SCANNING TIPS for best OCR accuracy:
    - Scan at 300 DPI (not phone camera)
    - Use black pen on white paper
    - Avoid folded / crumpled pages
    - Flatten pages fully before scanning
"""

from __future__ import annotations

import os
import csv
import sys

# Ensure project root is on path when run directly
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ocr.image_processor import preprocess_for_ocr, slice_into_lines
import cv2


def crop_lines(
    input_dir:  str = "data/raw_papers",
    output_dir: str = "data/images",
    csv_path:   str = "data/labels.csv",
) -> None:
    """
    Crop all exam paper images in *input_dir* into line images,
    save to *output_dir*, and write a template *csv_path* for labelling.

    Args:
        input_dir:  Folder containing scanned exam page images.
        output_dir: Folder where cropped line images will be saved.
        csv_path:   Output CSV path. Fill the 'text' column manually.
    """
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)

    supported = (".png", ".jpg", ".jpeg", ".bmp", ".tiff")
    image_files = sorted(
        f for f in os.listdir(input_dir)
        if f.lower().endswith(supported)
    )

    if not image_files:
        print(f"No images found in: {input_dir}")
        print("Put your scanned exam pages there and re-run.")
        return

    print(f"Found {len(image_files)} page(s) in '{input_dir}'")

    rows   = [["image_path", "text"]]   # CSV header
    idx    = 0
    failed = 0

    for fname in image_files:
        page_path = os.path.join(input_dir, fname)
        print(f"  Processing: {fname} ...", end=" ")

        try:
            preprocessed = preprocess_for_ocr(page_path)
            lines        = slice_into_lines(preprocessed)

            for line_img in lines:
                out_name = f"line_{idx:05d}.png"
                out_path = os.path.join(output_dir, out_name)
                cv2.imwrite(out_path, line_img)
                rows.append([out_path, ""])   # blank text — fill manually
                idx += 1

            print(f"{len(lines)} lines")

        except Exception as exc:
            print(f"FAILED — {exc}")
            failed += 1

    # Write template CSV
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerows(rows)

    print(f"\n{'='*55}")
    print(f"  Pages processed : {len(image_files) - failed} / {len(image_files)}")
    print(f"  Lines cropped   : {idx}")
    print(f"  CSV written     : {csv_path}")
    print(f"{'='*55}")
    print("\nNEXT STEPS:")
    print(f"  1. Open '{csv_path}' in Excel or Notepad")
    print(f"  2. Open each image in '{output_dir}'")
    print(f"  3. Type the correct text in the 'text' column")
    print(f"  4. Save the CSV")
    print(f"  5. Run fine-tuning:")
    print(f"       python -m ocr.finetune_trocr --data_csv {csv_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Crop exam pages into line images for TrOCR fine-tuning"
    )
    parser.add_argument(
        "--input_dir",  default="data/raw_papers",
        help="Folder with scanned exam page images",
    )
    parser.add_argument(
        "--output_dir", default="data/images",
        help="Folder to save cropped line images",
    )
    parser.add_argument(
        "--csv_path",   default="data/labels.csv",
        help="Output CSV template path",
    )
    args = parser.parse_args()

    crop_lines(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        csv_path=args.csv_path,
    )
