"""
Dataset for image captioning.

Expects a "long format" CSV (matches the Kaggle-provided train_captions.csv):
    image,caption
    train_000001.jpg,A child is climbing into a wooden building.
    train_000001.jpg,A little girl is climbing up a set of stairs.
    ...
(5 rows per image is fine — each row is treated as one training example,
so an image with 5 captions is naturally oversampled 5x per epoch, which
matches "train on images + their corresponding 5 captions".)

If your actual CSV has one row per image with caption_1..caption_5 columns
instead, use `load_wide_format_csv()` below to convert it first.
"""

import os
import sys
import random

import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from data.vocab import Vocabulary


def load_wide_format_csv(path: str, caption_cols=None) -> pd.DataFrame:
    """
    Converts a wide CSV (image, caption_1, caption_2, ..., caption_5)
    into the long format (image, caption) this pipeline expects.
    """
    df = pd.read_csv(path)
    if caption_cols is None:
        caption_cols = [c for c in df.columns if c.lower().startswith("caption")]
    id_col = [c for c in df.columns if c.lower() in ("image", "id", "filename")][0]

    long_rows = []
    for _, row in df.iterrows():
        for c in caption_cols:
            if pd.notna(row[c]):
                long_rows.append({"image": row[id_col], "caption": row[c]})
    return pd.DataFrame(long_rows)


def get_train_transforms():
    """Data augmentation for training, per assignment requirement (flips, rotation, jitter)."""
    return transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],  # ImageNet stats (matches pretrained CNN)
                              std=[0.229, 0.224, 0.225]),
    ])


def get_eval_transforms():
    """No augmentation for validation/test — just resize + normalize."""
    return transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                              std=[0.229, 0.224, 0.225]),
    ])


class CaptionDataset(Dataset):
    def __init__(self, df: pd.DataFrame, images_dir: str, vocab: Vocabulary,
                 transform=None, max_len: int = config.MAX_CAPTION_LEN):
        """
        df: DataFrame with columns ["image", "caption"] (long format)
        """
        self.df = df.reset_index(drop=True)
        self.images_dir = images_dir
        self.vocab = vocab
        self.transform = transform or get_eval_transforms()
        self.max_len = max_len

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        filename = row["image"]
        caption = row["caption"]

        img_path = os.path.join(self.images_dir, filename)
        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)

        token_ids = self.vocab.encode(caption, max_len=self.max_len)
        token_ids = torch.tensor(token_ids, dtype=torch.long)

        return image, token_ids, filename


class TestImageDataset(Dataset):
    """For inference: just images, no captions, keeps filenames for submission.csv."""
    def __init__(self, images_dir: str, transform=None):
        self.images_dir = images_dir
        self.filenames = sorted([
            f for f in os.listdir(images_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ])
        self.transform = transform or get_eval_transforms()

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        filename = self.filenames[idx]
        image = Image.open(os.path.join(self.images_dir, filename)).convert("RGB")
        image = self.transform(image)
        return image, filename


def build_dataloaders(vocab: Vocabulary = None, seed: int = config.SEED):
    """
    Loads captions_train.csv, builds/reuses vocab, splits train/val,
    and returns (train_loader, val_loader, vocab).
    """
    df = pd.read_csv(config.TRAIN_CAPTIONS_CSV)
    assert "image" in df.columns and "caption" in df.columns, (
        "TRAIN_CAPTIONS_CSV must have columns: image, caption "
        "(use load_wide_format_csv() first if your file is wide-format)"
    )

    if vocab is None:
        vocab = Vocabulary()
        vocab.build(df["caption"].tolist())

    # Split by unique image (not by row) so all 5 captions of an image
    # stay together on the same side of the split — avoids leakage.
    unique_images = df["image"].unique().tolist()
    random.Random(seed).shuffle(unique_images)
    n_val = int(len(unique_images) * config.VAL_SPLIT)
    val_images = set(unique_images[:n_val])
    train_images = set(unique_images[n_val:])

    train_df = df[df["image"].isin(train_images)]
    val_df = df[df["image"].isin(val_images)]

    train_ds = CaptionDataset(train_df, config.TRAIN_IMAGES_DIR, vocab,
                               transform=get_train_transforms())
    val_ds = CaptionDataset(val_df, config.TRAIN_IMAGES_DIR, vocab,
                             transform=get_eval_transforms())

    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE,
                               shuffle=True, num_workers=config.NUM_WORKERS,
                               pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=config.BATCH_SIZE,
                             shuffle=False, num_workers=config.NUM_WORKERS,
                             pin_memory=True)

    print(f"[Data] {len(train_images)} train images / {len(val_images)} val images "
          f"({len(train_df)} / {len(val_df)} caption rows)")

    return train_loader, val_loader, vocab
