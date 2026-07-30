"""
Inference script: runs the trained model on the unlabelled test set and
writes predictions to submission.csv in the exact format the competition
requires: two columns, "Id,Caption".

Usage:
    python infer.py
"""

import os
import sys
import csv

import torch
from torch.utils.data import DataLoader

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import config
from data.dataset import TestImageDataset, get_eval_transforms
from data.vocab import Vocabulary
from models.captioner import ImageCaptioningTransformer


def load_model_and_vocab(checkpoint_path: str, device):
    vocab = Vocabulary.load(os.path.join(config.CHECKPOINT_DIR, "vocab.json"))

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = ImageCaptioningTransformer(
        vocab_size=checkpoint["vocab_size"],
        pad_idx=checkpoint["pad_idx"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(f"[Infer] Loaded checkpoint from epoch {checkpoint['epoch']} "
          f"(val_loss={checkpoint['val_loss']:.4f})")
    return model, vocab


@torch.no_grad()
def generate_captions(model, vocab, test_loader, device):
    start_idx = vocab.word2idx[config.START_TOKEN]
    end_idx = vocab.word2idx[config.END_TOKEN]

    results = []  # list of (filename, caption)

    for images, filenames in test_loader:
        images = images.to(device)

        generated_ids = model.generate_greedy(
            images, start_idx=start_idx, end_idx=end_idx, max_len=config.MAX_GEN_LEN
        )  # (B, gen_len)

        for i in range(len(filenames)):
            caption = vocab.decode(generated_ids[i].tolist())
            results.append((filenames[i], caption))

    return results


def write_submission(results, output_path: str):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Id", "Caption"])  # exact header the assignment requires
        for filename, caption in results:
            writer.writerow([filename, caption])
    print(f"[Infer] Wrote {len(results)} predictions to {output_path}")


def main():
    device = config.DEVICE
    print(f"[Infer] Using device: {device}")

    checkpoint_path = os.path.join(config.CHECKPOINT_DIR, "best_model.pt")
    model, vocab = load_model_and_vocab(checkpoint_path, device)

    test_dataset = TestImageDataset(config.TEST_IMAGES_DIR, transform=get_eval_transforms())
    test_loader = DataLoader(
        test_dataset, batch_size=config.BATCH_SIZE, shuffle=False,
        num_workers=config.NUM_WORKERS
    )
    print(f"[Infer] {len(test_dataset)} test images found")

    results = generate_captions(model, vocab, test_loader, device)
    write_submission(results, config.SUBMISSION_OUTPUT_CSV)


if __name__ == "__main__":
    main()
