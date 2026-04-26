"""
ocr/finetune_trocr.py
======================
Fine-tune TrOCR on your own handwritten exam answer data.

USAGE:
    # Step 1 — collect training data (see ocr/crop_lines.py)
    # Step 2 — label lines in data/labels.csv
    # Step 3 — run fine-tuning:

    python -m ocr.finetune_trocr ^
        --data_csv  data/labels.csv ^
        --output_dir models/trocr-finetuned ^
        --epochs 15 ^
        --batch_size 4

LABELS CSV FORMAT (no header needed beyond first row):
    image_path,text
    data/images/line_00001.png,"Cloud computing is the delivery of services"
    data/images/line_00002.png,"over the internet on a pay-as-you-go basis"

HARDWARE:
    - GPU (NVIDIA): training takes ~30 min for 500 samples / 15 epochs
    - CPU only:     training takes several hours — reduce epochs to 5
"""

from __future__ import annotations

import os
import argparse

import pandas as pd
import torch
from PIL import Image
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import (
    TrOCRProcessor,
    VisionEncoderDecoderModel,
    get_linear_schedule_with_warmup,
)

from utils.logger import get_logger

log = get_logger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# Dataset
# ══════════════════════════════════════════════════════════════════════════════

class HandwritingDataset(Dataset):
    """
    PyTorch dataset for (line_image, ground_truth_text) pairs.

    Each row in the CSV must have columns:
        image_path  — path to a single-line handwriting image
        text        — the correct transcription of that line
    """

    def __init__(
        self,
        df: pd.DataFrame,
        processor: TrOCRProcessor,
        max_label_length: int = 128,
    ) -> None:
        self.df               = df.reset_index(drop=True)
        self.processor        = processor
        self.max_label_length = max_label_length

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]

        # ── Image ────────────────────────────────────────────────────────
        img = Image.open(row["image_path"]).convert("RGB")
        pixel_values = self.processor(
            img, return_tensors="pt"
        ).pixel_values.squeeze(0)   # shape: (3, H, W)

        # ── Label ────────────────────────────────────────────────────────
        encoding = self.processor.tokenizer(
            str(row["text"]),
            max_length=self.max_label_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        labels = encoding.input_ids.squeeze(0)

        # Replace pad token id with -100 so CrossEntropyLoss ignores padding
        pad_id = self.processor.tokenizer.pad_token_id
        labels[labels == pad_id] = -100

        return {"pixel_values": pixel_values, "labels": labels}


# ══════════════════════════════════════════════════════════════════════════════
# Training loop
# ══════════════════════════════════════════════════════════════════════════════

def train(
    data_csv:   str,
    output_dir: str,
    epochs:     int   = 15,
    batch_size: int   = 4,
    lr:         float = 5e-5,
    val_split:  float = 0.1,
) -> None:
    """
    Fine-tune TrOCR on the labelled dataset.

    Args:
        data_csv:   Path to labels CSV (columns: image_path, text).
        output_dir: Where to save the best fine-tuned model.
        epochs:     Number of training epochs (15 recommended).
        batch_size: Images per batch (reduce to 2 if you get OOM errors).
        lr:         Learning rate (5e-5 works well for TrOCR fine-tuning).
        val_split:  Fraction of data used for validation.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"  TrOCR Fine-Tuning")
    print(f"  Device    : {device}")
    print(f"  Data CSV  : {data_csv}")
    print(f"  Output    : {output_dir}")
    print(f"  Epochs    : {epochs}  |  Batch : {batch_size}  |  LR : {lr}")
    print(f"{'='*60}\n")

    # ── Load base model ───────────────────────────────────────────────────
    BASE_MODEL = "microsoft/trocr-base-handwritten"
    print(f"Loading base model: {BASE_MODEL} ...")
    processor = TrOCRProcessor.from_pretrained(BASE_MODEL)
    model     = VisionEncoderDecoderModel.from_pretrained(BASE_MODEL)
    model.to(device)

    # Required generation config
    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.config.pad_token_id           = processor.tokenizer.pad_token_id
    model.config.vocab_size             = model.config.decoder.vocab_size

    # ── Load & split data ─────────────────────────────────────────────────
    df = pd.read_csv(data_csv)
    df = df.dropna(subset=["image_path", "text"])
    df = df[df["image_path"].apply(os.path.exists)]  # skip missing files

    split      = max(1, int((1 - val_split) * len(df)))
    train_df   = df.iloc[:split]
    val_df     = df.iloc[split:]
    print(f"Dataset  : {len(df)} total | {len(train_df)} train | {len(val_df)} val\n")

    train_loader = DataLoader(
        HandwritingDataset(train_df, processor),
        batch_size=batch_size, shuffle=True,
        num_workers=0,          # set to 2+ on Linux/Mac
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        HandwritingDataset(val_df, processor),
        batch_size=batch_size, shuffle=False,
        num_workers=0,
    )

    # ── Optimiser + scheduler ─────────────────────────────────────────────
    optimizer    = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps  = len(train_loader) * epochs
    warmup_steps = total_steps // 10

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    os.makedirs(output_dir, exist_ok=True)
    best_val_loss = float("inf")

    # ── Epoch loop ────────────────────────────────────────────────────────
    for epoch in range(1, epochs + 1):

        # Train
        model.train()
        train_loss = 0.0
        for step, batch in enumerate(train_loader, 1):
            pixel_values = batch["pixel_values"].to(device)
            labels       = batch["labels"].to(device)

            outputs = model(pixel_values=pixel_values, labels=labels)
            loss    = outputs.loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            train_loss += loss.item()
            if step % 10 == 0:
                print(f"  Epoch {epoch} | Step {step}/{len(train_loader)} | "
                      f"loss={loss.item():.4f}", end="\r")

        avg_train = train_loss / len(train_loader)

        # Validate
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                pixel_values = batch["pixel_values"].to(device)
                labels       = batch["labels"].to(device)
                outputs = model(pixel_values=pixel_values, labels=labels)
                val_loss += outputs.loss.item()

        avg_val = val_loss / max(len(val_loader), 1)
        improved = "✓ BEST" if avg_val < best_val_loss else ""
        print(f"\nEpoch {epoch:02d}/{epochs} — "
              f"train={avg_train:.4f}  val={avg_val:.4f}  {improved}")

        # Save best checkpoint
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            model.save_pretrained(output_dir)
            processor.save_pretrained(output_dir)

    print(f"\n{'='*60}")
    print(f"  Fine-tuning complete!")
    print(f"  Best val loss : {best_val_loss:.4f}")
    print(f"  Model saved   : {output_dir}")
    print(f"{'='*60}\n")
    print("Next step — update config/settings.py:")
    print(f'  trocr_model = "{output_dir}"')


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fine-tune TrOCR on handwritten exam data"
    )
    parser.add_argument(
        "--data_csv",  required=True,
        help="Path to labels CSV with columns: image_path, text",
    )
    parser.add_argument(
        "--output_dir", default="models/trocr-finetuned",
        help="Directory to save the fine-tuned model",
    )
    parser.add_argument("--epochs",     type=int,   default=15)
    parser.add_argument("--batch_size", type=int,   default=4)
    parser.add_argument("--lr",         type=float, default=5e-5)
    parser.add_argument("--val_split",  type=float, default=0.1)

    args = parser.parse_args()
    train(
        data_csv=args.data_csv,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        val_split=args.val_split,
    )
