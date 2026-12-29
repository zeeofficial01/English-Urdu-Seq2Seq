"""PyTorch Dataset and dynamic-padding collate function for tokenized JSONL data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

REQUIRED_FIELDS = ("original_line_id", "english_ids", "urdu_ids")
PAD_ID = 0
SOS_ID = 2
EOS_ID = 3


def shift_targets(target_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Shift full target sequences into decoder inputs and gold targets.

    Kept alongside the dataset utilities for convenience; the model's
    ``cross_entropy_loss`` applies the same shift internally.
    """
    if target_ids.dim() != 2 or target_ids.size(1) < 2:
        raise ValueError("target_ids must have shape [batch, target_len] with target_len >= 2")
    return target_ids[:, :-1], target_ids[:, 1:]


class Seq2SeqDataset(Dataset):
    """Dataset over a Phase 7 tokenized JSONL split file.

    Each item exposes variable-length English and Urdu ID lists as tensors;
    padding is intentionally deferred to the batch collate function.
    """

    def __init__(
        self,
        jsonl_path: str | Path,
        pad_id: int = PAD_ID,
        sos_id: int = SOS_ID,
        eos_id: int = EOS_ID,
        validate_special_tokens: bool = True,
    ) -> None:
        self.jsonl_path = Path(jsonl_path)
        if not self.jsonl_path.is_file():
            raise FileNotFoundError(f"Tokenized JSONL file not found: {self.jsonl_path}")
        self.pad_id = int(pad_id)
        self.sos_id = int(sos_id)
        self.eos_id = int(eos_id)
        self.records: list[dict[str, Any]] = []

        with self.jsonl_path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSONL in {self.jsonl_path} line {line_number}: {exc}"
                    ) from exc
                for field in REQUIRED_FIELDS:
                    if field not in record:
                        raise ValueError(
                            f"Missing field '{field}' in {self.jsonl_path} line {line_number}"
                        )
                english_ids = record["english_ids"]
                urdu_ids = record["urdu_ids"]
                if not isinstance(english_ids, list) or not english_ids:
                    raise ValueError(
                        f"english_ids must be a non-empty list in {self.jsonl_path} line {line_number}"
                    )
                if not isinstance(urdu_ids, list) or not urdu_ids:
                    raise ValueError(
                        f"urdu_ids must be a non-empty list in {self.jsonl_path} line {line_number}"
                    )
                if any(not isinstance(token_id, int) for token_id in english_ids):
                    raise ValueError(f"Non-integer English ID at line {line_number}")
                if any(not isinstance(token_id, int) for token_id in urdu_ids):
                    raise ValueError(f"Non-integer Urdu ID at line {line_number}")
                if self.pad_id in english_ids:
                    raise ValueError(f"Pre-padding found in english_ids at line {line_number}")
                if self.pad_id in urdu_ids:
                    raise ValueError(f"Pre-padding found in urdu_ids at line {line_number}")
                if validate_special_tokens:
                    if len(urdu_ids) < 2:
                        raise ValueError(f"Urdu target too short at line {line_number}")
                    if urdu_ids[0] != self.sos_id or urdu_ids[-1] != self.eos_id:
                        raise ValueError(
                            f"Urdu target must start with <SOS> and end with <EOS> at line {line_number}"
                        )

                self.records.append(
                    {
                        "original_line_id": int(record["original_line_id"]),
                        "source_line_ids": record.get("source_line_ids", ""),
                        "duplicate_count": int(record.get("duplicate_count", 0)),
                        "english_ids": torch.tensor(english_ids, dtype=torch.long),
                        "urdu_ids": torch.tensor(urdu_ids, dtype=torch.long),
                    }
                )

        if not self.records:
            raise ValueError(f"No records loaded from {self.jsonl_path}")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.records[index]


def collate_sequences(
    batch: list[dict[str, Any]],
    pad_id: int = PAD_ID,
) -> dict[str, Any]:
    """Dynamically pad a batch to its own max source/target lengths.

    Returns a dictionary containing:
        source_ids: ``[batch, batch_max_source_len]`` padded on the right.
        source_lengths: ``[batch]`` true source token counts.
        source_mask: bool ``[batch, batch_max_source_len]``, True=valid token.
        target_ids: ``[batch, batch_max_target_len]`` padded on the right.
        target_lengths: ``[batch]`` true target ID counts (incl. SOS/EOS).
        target_mask: bool ``[batch, batch_max_target_len]``, True=valid ID.
        original_line_id: Long tensor ``[batch]``.
        source_line_ids: list of provenance strings.
        duplicate_count: Long tensor ``[batch]``.
    """
    if not batch:
        raise ValueError("Cannot collate an empty batch")

    pad_id = int(pad_id)
    batch_size = len(batch)
    source_lengths = torch.tensor(
        [item["english_ids"].size(0) for item in batch], dtype=torch.long
    )
    target_lengths = torch.tensor(
        [item["urdu_ids"].size(0) for item in batch], dtype=torch.long
    )
    max_source = int(source_lengths.max().item())
    max_target = int(target_lengths.max().item())
    if max_source <= 0 or max_target <= 0:
        raise ValueError("Empty sequences cannot be collated")

    source_ids = torch.full((batch_size, max_source), pad_id, dtype=torch.long)
    target_ids = torch.full((batch_size, max_target), pad_id, dtype=torch.long)
    original_line_ids = torch.empty(batch_size, dtype=torch.long)
    duplicate_count = torch.empty(batch_size, dtype=torch.long)
    source_line_ids: list[str] = []

    for index, item in enumerate(batch):
        en = item["english_ids"]
        ur = item["urdu_ids"]
        en_len = en.size(0)
        ur_len = ur.size(0)
        if en_len != int(source_lengths[index].item()):
            raise ValueError("Inconsistent source length during collation")
        if ur_len != int(target_lengths[index].item()):
            raise ValueError("Inconsistent target length during collation")
        source_ids[index, :en_len] = en
        target_ids[index, :ur_len] = ur
        original_line_ids[index] = int(item["original_line_id"])
        duplicate_count[index] = int(item.get("duplicate_count", 0))
        source_line_ids.append(str(item.get("source_line_ids", "")))

    position_source = torch.arange(max_source, dtype=torch.long).unsqueeze(0)
    position_target = torch.arange(max_target, dtype=torch.long).unsqueeze(0)
    source_mask = position_source < source_lengths.unsqueeze(1)
    target_mask = position_target < target_lengths.unsqueeze(1)

    return {
        "source_ids": source_ids,
        "source_lengths": source_lengths,
        "source_mask": source_mask,
        "target_ids": target_ids,
        "target_lengths": target_lengths,
        "target_mask": target_mask,
        "original_line_id": original_line_ids,
        "source_line_ids": source_line_ids,
        "duplicate_count": duplicate_count,
    }
