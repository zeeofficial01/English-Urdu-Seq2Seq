"""DataLoader builders with dynamic padding for tokenized JSONL splits."""

from __future__ import annotations

from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .dataset import PAD_ID, Seq2SeqDataset, collate_sequences


def build_dataloader(
    jsonl_path: str | Path,
    batch_size: int = 16,
    shuffle: bool = False,
    num_workers: int = 0,
    pad_id: int = PAD_ID,
    seed: int = 42,
    drop_last: bool = False,
) -> DataLoader:
    """Build a CPU-friendly DataLoader using dynamic padding per batch.

    ``num_workers`` defaults to 0 and ``pin_memory`` is disabled because the
    target environment is CPU-only. A seeded generator makes shuffling
    reproducible when ``shuffle=True``.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if num_workers < 0:
        raise ValueError("num_workers must be non-negative")

    dataset = Seq2SeqDataset(jsonl_path, pad_id=pad_id)
    collate_fn = partial(collate_sequences, pad_id=pad_id)
    generator = None
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(int(seed))

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
        drop_last=drop_last,
        pin_memory=False,
        generator=generator,
    )


def build_split_dataloaders(
    processed_dir: str | Path = "data/processed",
    batch_size: int = 16,
    num_workers: int = 0,
    pad_id: int = PAD_ID,
    seed: int = 42,
    shuffle_train: bool = True,
) -> dict[str, DataLoader]:
    """Build train/validation/test DataLoaders from the existing tokenized files."""
    base = Path(processed_dir)
    return {
        "train": build_dataloader(
            base / "tokenized_train.jsonl",
            batch_size=batch_size,
            shuffle=shuffle_train,
            num_workers=num_workers,
            pad_id=pad_id,
            seed=seed,
        ),
        "validation": build_dataloader(
            base / "tokenized_validation.jsonl",
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pad_id=pad_id,
            seed=seed,
        ),
        "test": build_dataloader(
            base / "tokenized_test.jsonl",
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pad_id=pad_id,
            seed=seed,
        ),
    }
