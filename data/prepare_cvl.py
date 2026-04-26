

from __future__ import annotations

import os
import sys
import csv
import argparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def parse_filename(fname: str):
    """
    Parse CVL filename: '0074-2-cropped.tif'
    Returns (writer_id, line_num) e.g. ('0074', '2')
    Returns None if not a valid CVL filename.
    """
    base = os.path.splitext(fname)[0]          # '0074-2-cropped'
    base = base.replace("-cropped", "")        # '0074-2'
    parts = base.split("-")
    if len(parts) >= 2:
        return parts[0], parts[1]
    return None


def build_image_index(cvl_dir: str) -> dict:
    """
    Scan CVL folder and build index:
    { (writer_id, line_num): full_tif_path }
    e.g. { ('0074', '2'): 'C:\\...\\0074-2-cropped.tif' }
    """
    index = {}
    for fname in os.listdir(cvl_dir):
        if not fname.lower().endswith(".tif"):
            continue
        parsed = parse_filename(fname)
        if parsed:
            writer_id, line_num = parsed
            index[(writer_id, line_num)] = os.path.join(cvl_dir, fname)
    return index


def convert_tif_to_png(tif_path: str, out_path: str) -> bool:
    """Convert a TIF file to PNG. Returns True on success."""
    try:
        from PIL import Image
        img = Image.open(tif_path).convert("RGB")
        img.save(out_path, "PNG")
        return True
    except Exception as e:
        print(f"  WARNING: Could not convert {tif_path}: {e}")
        return False


def prepare_cvl_huggingface(
    cvl_dir:     str,
    output_dir:  str = "data/images",
    csv_path:    str = "data/labels.csv",
    max_samples: int = 1604,
) -> None:
    """
    Fetch CVL ground truth from HuggingFace, match to local TIF images,
    convert TIF -> PNG, and write labels.csv.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print("Installing required packages...")
        os.system("pip install datasets pillow --quiet")
        from datasets import load_dataset

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)

    print("=" * 60)
    print("  CVL Dataset Preparation")
    print("=" * 60)
    print(f"\n  CVL images : {cvl_dir}")
    print(f"  Output dir : {output_dir}")
    print(f"  CSV path   : {csv_path}")

    # ── Step 1: Index local TIF files ─────────────────────────────────────
    print(f"\n[1/4] Scanning local TIF images...")
    image_index = build_image_index(cvl_dir)
    print(f"      Found {len(image_index)} TIF images")

    if not image_index:
        print(f"ERROR: No TIF files found in: {cvl_dir}")
        print("Check the path and try again.")
        return

    # ── Step 2: Download CVL ground truth from HuggingFace ───────────────
    print(f"\n[2/4] Downloading CVL ground truth from HuggingFace...")
    print("      (First run: ~2-5 minutes)\n")

    dataset = None
    sources = [
        ("TTEC-data/cvl-handwriting", "train"),
        ("Teklia/CVL",                "train"),
        ("ys7yoo/cvl-database",       "train"),
    ]

    for repo, split in sources:
        try:
            print(f"      Trying: {repo}...")
            dataset = load_dataset(repo, split=split, trust_remote_code=True)
            print(f"      Loaded {len(dataset)} samples from {repo}")
            break
        except Exception as e:
            print(f"      Failed: {e}")
            continue

    if dataset is None:
        print("\n  All HuggingFace sources failed.")
        print("  Falling back to manual label matching...\n")
        _fallback_no_labels(image_index, output_dir, csv_path, max_samples)
        return

    # ── Step 3: Match HuggingFace labels to local images ─────────────────
    print(f"\n[3/4] Matching labels to local images...")

    # Inspect dataset columns
    print(f"      Dataset columns: {dataset.column_names}")

    rows    = [["image_path", "text"]]
    matched = 0
    skipped = 0

    for i, sample in enumerate(dataset):
        if matched >= max_samples:
            break

        # Try to get writer_id and line_num from dataset fields
        writer_id = None
        line_num  = None
        text      = None

        # Common column name patterns in CVL datasets
        for id_col in ["writer_id", "writer", "id", "image_id", "filename"]:
            if id_col in sample:
                val = str(sample[id_col])
                # Try to parse writer_id and line_num from filename-style id
                if "-" in val:
                    parts = val.replace("-cropped", "").split("-")
                    if len(parts) >= 2:
                        writer_id = parts[0].zfill(4)
                        line_num  = parts[1]
                else:
                    writer_id = val.zfill(4)
                break

        for txt_col in ["text", "transcription", "label", "ground_truth"]:
            if txt_col in sample and sample[txt_col]:
                text = str(sample[txt_col]).strip()
                break

        if not writer_id or not text or len(text) < 2:
            skipped += 1
            continue

        # Try multiple line numbers to find a match
        tif_path = None
        for ln in [line_num, str(i % 8 + 1)] if line_num else [str(i % 8 + 1)]:
            key = (writer_id, ln)
            if key in image_index:
                tif_path = image_index[key]
                break

        if not tif_path:
            skipped += 1
            continue

        # Convert TIF to PNG
        out_name = f"line_{matched:05d}.png"
        out_path = os.path.join(output_dir, out_name)

        if convert_tif_to_png(tif_path, out_path):
            rows.append([out_path, text])
            matched += 1
            if matched % 100 == 0:
                print(f"      Matched {matched}...", end="\r")

    # ── Step 4: Write CSV ─────────────────────────────────────────────────
    print(f"\n[4/4] Writing CSV...")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerows(rows)

    _print_summary(matched, skipped, csv_path, output_dir)


def _fallback_no_labels(
    image_index: dict,
    output_dir:  str,
    csv_path:    str,
    max_samples: int,
) -> None:
    """
    When no label source is available, convert all TIF images to PNG
    and create a template CSV with blank text column for manual labelling.
    """
    print("  Creating template CSV for manual labelling...")
    print("  You will need to fill in the 'text' column manually.\n")

    rows    = [["image_path", "text"]]
    saved   = 0
    items   = list(image_index.items())[:max_samples]

    for (writer_id, line_num), tif_path in items:
        out_name = f"line_{saved:05d}.png"
        out_path = os.path.join(output_dir, out_name)
        if convert_tif_to_png(tif_path, out_path):
            rows.append([out_path, ""])   # blank — fill manually
            saved += 1
            if saved % 100 == 0:
                print(f"  Converted {saved}...", end="\r")

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerows(rows)

    print(f"\n  Converted {saved} TIF images to PNG")
    print(f"  Template CSV written: {csv_path}")
    print(f"\n  NEXT STEPS:")
    print(f"  1. Open {csv_path} in Excel")
    print(f"  2. Open each image in {output_dir}")
    print(f"  3. Type the correct text in the 'text' column")
    print(f"  4. Save the CSV")
    print(f"  5. Run: python -m ocr.finetune_trocr --data_csv {csv_path}")


def _print_summary(matched: int, skipped: int,
                   csv_path: str, output_dir: str) -> None:
    print(f"\n{'='*60}")
    print(f"  Done!")
    print(f"  Matched & saved : {matched} samples")
    print(f"  Skipped         : {skipped}")
    print(f"  CSV             : {csv_path}")
    print(f"  Images          : {output_dir}")
    print(f"{'='*60}")

    if matched < 100:
        print(f"\n  WARNING: Only {matched} matched samples.")
        print(f"  This may not be enough for good fine-tuning.")
        print(f"  Consider manually labelling more images.")
    else:
        print(f"\n  NEXT — Run fine-tuning:")
        print(f"    cd E:\\AutomaticGrader")
        print(f"    set PYTHONPATH=E:\\AutomaticGrader")
        print(f"    python -m ocr.finetune_trocr ^")
        print(f"        --data_csv {csv_path} ^")
        print(f"        --output_dir models/trocr-finetuned ^")
        print(f"        --epochs 15 ^")
        print(f"        --batch_size 4")
        print()
        print(f"  AFTER fine-tuning, update config/settings.py:")
        print(f'    trocr_model = "models/trocr-finetuned"')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Convert CVL dataset to labels.csv for TrOCR fine-tuning"
    )
    parser.add_argument(
        "--cvl_dir",
        default=r"C:\Users\prath\Downloads\cvl-database-cropped-1-1\cvl-database-cropped-1-1",
        help="Path to folder containing CVL TIF images",
    )
    parser.add_argument(
        "--output_dir",
        default="data/images",
        help="Where to save converted PNG images",
    )
    parser.add_argument(
        "--csv_path",
        default="data/labels.csv",
        help="Output CSV path",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=1604,
        help="Max samples to process (default: all 1604)",
    )
    args = parser.parse_args()

    prepare_cvl_huggingface(
        cvl_dir=args.cvl_dir,
        output_dir=args.output_dir,
        csv_path=args.csv_path,
        max_samples=args.max_samples,
    )
