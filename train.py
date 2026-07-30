"""
Training script for the Transformer-based Image Captioning VLM.

Usage:
    python train.py

Before running:
    1. Extract train_images.zip -> ./train_images/
    2. Place train_captions.csv in the project root
    3. Adjust config.py if your paths differ
"""

import os
import sys
import time

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import config
from data.dataset import build_dataloaders
from data.vocab import Vocabulary
from models.captioner import ImageCaptioningTransformer


def set_seed(seed: int):
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, dataloader, optimizer, criterion, device, grad_clip):
    model.train()
    total_loss = 0.0
    num_batches = 0

    for images, captions, _filenames in dataloader:
        images = images.to(device)
        captions = captions.to(device)

        captions_in = captions[:, :-1]   # input to decoder (excludes <end>)
        captions_target = captions[:, 1:]  # what we predict (excludes <start>)

        optimizer.zero_grad()
        logits = model(images, captions_in)  # (B, seq_len, vocab_size)

        loss = criterion(
            logits.reshape(-1, logits.size(-1)),
            captions_target.reshape(-1)
        )
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    return total_loss / max(num_batches, 1)


@torch.no_grad()
def validate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    num_batches = 0

    for images, captions, _filenames in dataloader:
        images = images.to(device)
        captions = captions.to(device)

        captions_in = captions[:, :-1]
        captions_target = captions[:, 1:]

        logits = model(images, captions_in)
        loss = criterion(
            logits.reshape(-1, logits.size(-1)),
            captions_target.reshape(-1)
        )

        total_loss += loss.item()
        num_batches += 1

    return total_loss / max(num_batches, 1)


def main():
    set_seed(config.SEED)
    device = config.DEVICE
    print(f"[Train] Using device: {device}")

    # 1. Data
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    train_loader, val_loader, vocab = build_dataloaders()
    vocab.save(os.path.join(config.CHECKPOINT_DIR, "vocab.json"))
    print(f"[Train] Vocab size: {len(vocab)}")

    # 2. Model
    pad_idx = vocab.word2idx[config.PAD_TOKEN]
    model = ImageCaptioningTransformer(vocab_size=len(vocab), pad_idx=pad_idx).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Train] Total params: {total_params:,} | Trainable: {trainable_params:,}")

    # 3. Loss / Optimizer / Scheduler
    # ignore_index=pad_idx: padding positions don't contribute to the loss
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
    )
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    # 4. Training loop
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    best_val_loss = float("inf")

    for epoch in range(1, config.NUM_EPOCHS + 1):
        start = time.time()

        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, config.GRAD_CLIP)
        val_loss = validate(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        elapsed = time.time() - start
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"[Epoch {epoch}/{config.NUM_EPOCHS}] "
              f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
              f"lr={current_lr:.2e}  time={elapsed:.1f}s")

        # Save the best model so far
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            checkpoint_path = os.path.join(config.CHECKPOINT_DIR, "best_model.pt")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "vocab_size": len(vocab),
                "pad_idx": pad_idx,
            }, checkpoint_path)
            print(f"  -> New best model saved (val_loss={val_loss:.4f})")

        # Always save the latest checkpoint too, in case training is interrupted
        latest_path = os.path.join(config.CHECKPOINT_DIR, "latest_model.pt")
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": val_loss,
            "vocab_size": len(vocab),
            "pad_idx": pad_idx,
        }, latest_path)

    print(f"[Train] Done. Best val_loss={best_val_loss:.4f}")


if __name__ == "__main__":
    main()