#!/usr/bin/env python3
"""Phase 10: final test-set evaluation of the Epoch 4 best checkpoint.

This script performs inference only (CPU-only, ``model.eval()`` and
``torch.no_grad()``). It never creates an optimizer, computes gradients, calls
``backward()``, or updates model weights.

Inputs (read-only):
  - checkpoints/best_model.pt
  - data/processed/splits/test.csv
  - data/processed/tokenized_test.jsonl
  - data/processed/vocab_en.json
  - data/processed/vocab_ur.json
  - configs/model.yaml, configs/training.yaml
  - results/training_history.csv

Outputs:
  - results/test_predictions.csv
  - results/evaluation_metrics.json
  - results/translation_examples.txt
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import resource
import statistics
import sys
import time
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import sacrebleu
import torch
import yaml
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from models import Seq2Seq  # noqa: E402
from training.dataloader import build_dataloader  # noqa: E402

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None


BEST_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "best_model.pt"
TEST_CSV = PROJECT_ROOT / "data" / "processed" / "splits" / "test.csv"
TEST_JSONL = PROJECT_ROOT / "data" / "processed" / "tokenized_test.jsonl"
VOCAB_EN = PROJECT_ROOT / "data" / "processed" / "vocab_en.json"
VOCAB_UR = PROJECT_ROOT / "data" / "processed" / "vocab_ur.json"
MODEL_CONFIG_PATH = PROJECT_ROOT / "configs" / "model.yaml"
TRAINING_CONFIG_PATH = PROJECT_ROOT / "configs" / "training.yaml"
HISTORY_CSV = PROJECT_ROOT / "results" / "training_history.csv"

PREDICTIONS_CSV = PROJECT_ROOT / "results" / "test_predictions.csv"
METRICS_JSON = PROJECT_ROOT / "results" / "evaluation_metrics.json"
EXAMPLES_TXT = PROJECT_ROOT / "results" / "translation_examples.txt"

EXPECTED_BEST_CHECKPOINT_EPOCH = 4
EXPECTED_BEST_VAL_LOSS = 1.9081165060416874
EXPECTED_TEST_ROWS = 2380
MAX_DECODE_STEPS = 60
BATCH_SIZE = 16
SEED = 42
NUM_THREADS = 2

EXPECTED_INPUT_HASHES = {
    "data/processed/splits/test.csv": "30ffd8202cb4608df106b4eebc215c9aa8967cbca088c82ca155bf2b0a7ba922",
    "data/processed/tokenized_test.jsonl": "60cfade070d8bc92dd915a76c2969086b613cb2cd04fb89526215acb01c7d780",
    "data/processed/vocab_en.json": "faaa794511c6c09425403b4a7203a3af43ae91ac3de8f50eb4d4c7a9367aef9f",
    "data/processed/vocab_ur.json": "a72ee9ad719ed2288bc5d5ec25ae3997edc9f5572900d195caa958caf78e7ffe",
    "checkpoints/best_model.pt": "0ac812b8e212203e9c8ee78ce836eab5b3c9ceb67fb05d320f0049fd77388dcd",
    "checkpoints/last_model.pt": "329ff6744bce0460d8fef2f1e03de223f05e36f1e6b05182c52af057c2fb7f99",
    "configs/model.yaml": None,  # recorded pre-run; not asserted against a stale value
    "configs/training.yaml": "375afdaee1e401ac78f21d60a14dc9217c8cda80879a740fb5450c9e4abb3cdc",
    "results/training_history.csv": "42ced9ae42235f390c11fd9e13ec7e278d3103a5789d17543c4d85e460e6f9cb",
}

WORD_JOINERS = {"\u200c", "\u200d"}  # ZWNJ, ZWJ
OPENING_PUNCT = set("([{«“„‘¿¡")
GLUE_PUNCT = set("/-_=\\")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def is_word_char(ch: str) -> bool:
    return unicodedata.category(ch)[0] in {"L", "N", "M"} or ch in WORD_JOINERS


def detokenize_urdu(tokens: list[str]) -> str:
    """Reconstruct readable Urdu text from word-level tokens.

    Closing punctuation attaches to the previous token; opening punctuation and
    glue characters (``/``, ``-``, ``_``, ``=``, ``\\``) attach without spacing.
    This reconstructs all 2,380 normalized test references exactly.
    """
    out = ""
    glue_or_open = False
    for token in tokens:
        if not token:
            continue
        has_word = any(is_word_char(ch) for ch in token)
        if has_word:
            if out and not glue_or_open:
                out += " "
            out += token
            glue_or_open = False
        elif all(ch in GLUE_PUNCT for ch in token):
            out += token
            glue_or_open = True
        elif all(ch in OPENING_PUNCT for ch in token):
            if out and not glue_or_open:
                out += " "
            out += token
            glue_or_open = True
        else:
            # Closing punctuation attaches directly to the previous token.
            out += token
            glue_or_open = False
    return out


def state_dict_checksum(state_dict: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for key in sorted(state_dict):
        tensor = state_dict[key].detach().cpu().contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(str(tensor.dtype).encode("utf-8"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def memory_snapshot() -> dict[str, float | None]:
    process_rss_mb = None
    system_available_mb = None
    system_total_mb = None
    if psutil is not None:
        try:
            process_rss_mb = psutil.Process().memory_info().rss / (1024.0 ** 2)
            vm = psutil.virtual_memory()
            system_available_mb = vm.available / (1024.0 ** 2)
            system_total_mb = vm.total / (1024.0 ** 2)
        except Exception:
            pass
    return {
        "process_rss_mb": process_rss_mb,
        "system_available_mb": system_available_mb,
        "system_total_mb": system_total_mb,
    }


def resource_peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def multiset_token_f1(hyp_tokens: list[str], ref_tokens: list[str]) -> float:
    if not hyp_tokens or not ref_tokens:
        return 0.0
    overlap = sum((Counter(hyp_tokens) & Counter(ref_tokens)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(hyp_tokens)
    recall = overlap / len(ref_tokens)
    return 2.0 * precision * recall / (precision + recall)


def classify(exact_match: bool, token_f1: float) -> str:
    if exact_match:
        return "correct"
    if token_f1 >= 0.30:
        return "partial"
    return "incorrect"


def percentile(sorted_values: list[float], p: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    rank = (len(sorted_values) - 1) * p / 100.0
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return float(sorted_values[low])
    return float(sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (rank - low))


def distribution_summary(values: list[float]) -> dict[str, float]:
    if not values:
        return {"count": 0, "min": 0.0, "max": 0.0, "mean": 0.0, "median": 0.0, "std": 0.0}
    ordered = sorted(values)
    mean = statistics.fmean(ordered)
    std = statistics.pstdev(ordered) if len(ordered) > 1 else 0.0
    return {
        "count": len(ordered),
        "min": float(ordered[0]),
        "max": float(ordered[-1]),
        "mean": float(mean),
        "median": float(statistics.median(ordered)),
        "std": float(std),
        "p10": percentile(ordered, 10),
        "p25": percentile(ordered, 25),
        "p75": percentile(ordered, 75),
        "p90": percentile(ordered, 90),
    }


def pick_evenly(items: list[Any], k: int) -> list[Any]:
    """Deterministically pick up to k items evenly spread through a list."""
    if k <= 0 or not items:
        return []
    if k >= len(items):
        return list(items)
    if k == 1:
        return [items[0]]
    positions = [round(i * (len(items) - 1) / (k - 1)) for i in range(k)]
    picked: list[Any] = []
    seen: set[int] = set()
    for position in positions:
        if position not in seen:
            seen.add(position)
            picked.append(items[position])
    for index, item in enumerate(items):
        if len(picked) >= k:
            break
        if index not in seen:
            seen.add(index)
            picked.append(item)
    return picked


def format_example(
    label: str,
    record: dict[str, Any],
    *,
    include_scoring_note: bool = True,
) -> str:
    lines = [
        "=" * 78,
        f"{label} | {record['length_bucket']} | {record['classification']}",
        (
            f"original_line_id={record['original_line_id']} | test_index={record['test_index']} "
            f"| reference_tokens={record['reference_token_count']} "
            f"| predicted_tokens={record['predicted_token_count']}"
        ),
        (
            f"sentence_chrf={record['sentence_chrf']:.2f} | token_f1={record['token_f1']:.4f} "
            f"| exact_match={record['exact_match']}"
        ),
        (
            f"flags: emitted_eos={record['emitted_eos']} eos_step={record['eos_step']} "
            f"source_unk={record['source_unk_count']} predicted_unk={record['predicted_unk_count']} "
            f"adjacent_repeats={record['adjacent_repeat_count']} "
            f"premature_eos={record['premature_eos']} max_length_reached={record['max_length_reached']}"
        ),
        f"English input: {record['english']}",
        f"Actual Urdu reference: {record['reference_urdu']}",
    ]
    if record["english"] != record["english_normalized"]:
        lines.append(f"Model input (normalized): {record['english_normalized']}")
    if record["reference_urdu"] != record["reference_urdu_normalized"] and include_scoring_note:
        lines.append(f"Scoring reference (normalized): {record['reference_urdu_normalized']}")
    prediction_display = record["predicted_urdu"] if record["predicted_urdu"] else "(empty prediction)"
    lines.append(f"Model prediction: {prediction_display}")
    if record["predicted_unk_count"] > 0:
        lines.append(
            f"Note: {record['predicted_unk_count']} predicted unknown token(s) (reserved id 1) "
            "were omitted from the displayed prediction; see test_predictions.csv."
        )
    return "\n".join(lines)


def write_examples(
    records: list[dict[str, Any]],
    path: Path,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    buckets = [
        ("short", lambda length: length <= 5, "Short sentences (reference 1-5 tokens)"),
        ("medium", lambda length: 6 <= length <= 9, "Medium sentences (reference 6-9 tokens)"),
        ("long", lambda length: length >= 10, "Long sentences (reference >=10 tokens)"),
    ]
    primary_selected: list[dict[str, Any]] = []
    primary_indices: set[int] = set()
    bucket_summaries: list[dict[str, Any]] = []

    for bucket_name, predicate, _ in buckets:
        bucket_records = [r for r in records if predicate(r["reference_token_count"])]
        groups = {
            cls: sorted([r for r in bucket_records if r["classification"] == cls], key=lambda r: r["test_index"])
            for cls in ("correct", "partial", "incorrect")
        }
        selected: list[dict[str, Any]] = []
        selected_indices: set[int] = set()
        quota = 5
        leftovers: list[dict[str, Any]] = []
        for cls in ("correct", "partial", "incorrect"):
            picks = pick_evenly(groups[cls], min(quota, len(groups[cls])))
            for pick in picks:
                selected.append(pick)
                selected_indices.add(pick["test_index"])
            leftovers.extend([r for r in groups[cls] if r["test_index"] not in {p["test_index"] for p in picks}])
        leftovers.sort(key=lambda r: r["test_index"])
        target = 15
        leftover_cursor = 0
        while len(selected) < target and leftover_cursor < len(leftovers):
            candidate = leftovers[leftover_cursor]
            leftover_cursor += 1
            if candidate["test_index"] not in selected_indices:
                selected.append(candidate)
                selected_indices.add(candidate["test_index"])
        selected.sort(key=lambda r: r["test_index"])
        primary_selected.extend(selected)
        primary_indices.update(selected_indices)
        bucket_summaries.append(
            {
                "bucket": bucket_name,
                "available": len(bucket_records),
                "selected": len(selected),
                "selected_classification_counts": dict(Counter(r["classification"] for r in selected)),
                "available_classification_counts": dict(Counter(r["classification"] for r in bucket_records)),
            }
        )

    error_sections = [
        ("predicted_unk", "Predicted unknown tokens", lambda r: r["predicted_unk_count"] > 0),
        ("source_unk", "Source sentences containing unknown tokens", lambda r: r["source_unk_count"] > 0),
        ("repeated_words", "Adjacent repeated words", lambda r: r["adjacent_repeat_count"] > 0),
        (
            "premature_eos",
            "Premature EOS (shorter than reference)",
            lambda r: r["premature_eos"],
        ),
        ("empty_prediction", "Empty prediction (EOS as first generated token)", lambda r: r["empty_prediction"]),
        ("max_length", "Maximum-length decoding (no EOS within 60 steps)", lambda r: r["max_length_reached"]),
    ]
    error_selected: dict[str, list[dict[str, Any]]] = {}
    for key, _, predicate in error_sections:
        matches = sorted([r for r in records if predicate(r)], key=lambda r: r["test_index"])
        unseen = [r for r in matches if r["test_index"] not in primary_indices]
        pool = unseen if unseen else matches
        error_selected[key] = pick_evenly(pool, min(3, len(pool)))

    lines: list[str] = []
    lines.append("Phase 10 - Final Model Evaluation: Translation Examples")
    lines.append("=" * 78)
    lines.append(f"Checkpoint: {metadata['checkpoint_path']} (Epoch {metadata['checkpoint_epoch']})")
    lines.append(f"Checkpoint SHA-256: {metadata['checkpoint_sha256']}")
    lines.append(f"Decoding: greedy autoregressive, max_steps={MAX_DECODE_STEPS}, batch_size={BATCH_SIZE}")
    lines.append(f"Test records: {len(records)}")
    lines.append(
        "Displayed predictions omit all reserved IDs (PAD=0, UNK=1, SOS=2, EOS=3); "
        "predicted unknown-token counts are reported in metadata and CSV."
    )
    lines.append(
        "Length buckets use the reference Urdu token count (excluding SOS/EOS): "
        "short=1-5, medium=6-9, long>=10."
    )
    lines.append(
        "Primary examples are a deterministic stratified sample (up to 5 per "
        "classification per length bucket, evenly spaced within each class)."
    )
    lines.append("Reference shown is the actual Urdu reference from test.csv; scoring uses urdu_normalized.")
    lines.append("")

    example_number = 0
    for bucket_name, _, title in buckets:
        lines.append("")
        lines.append("#" * 78)
        lines.append(f"# {title}")
        lines.append("#" * 78)
        for record in [r for r in primary_selected if r["length_bucket"] == bucket_name]:
            example_number += 1
            lines.append("")
            lines.append(format_example(f"Example {example_number:02d}", record))

    lines.append("")
    lines.append("")
    lines.append("#" * 78)
    lines.append("# Error-focused examples (up to 3 per phenomenon; unique from primary set where possible)")
    lines.append("#" * 78)
    for key, title, predicate in error_sections:
        all_matches = [r for r in records if predicate(r)]
        lines.append("")
        lines.append(f"## {title} - {len(all_matches)}/{len(records)} test records")
        if not all_matches:
            lines.append("None observed.")
            continue
        for record in error_selected[key]:
            example_number += 1
            lines.append("")
            lines.append(format_example(f"Example {example_number:02d} (error-focus: {key})", record))

    lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "primary_count": len(primary_selected),
        "primary_original_line_ids": [int(r["original_line_id"]) for r in primary_selected],
        "bucket_summaries": bucket_summaries,
        "error_focus": {
            key: {
                "matches": len([r for r in records if predicate(r)]),
                "selected_original_line_ids": [int(r["original_line_id"]) for r in error_selected[key]],
            }
            for key, _, predicate in error_sections
        },
        "total_examples_printed": example_number,
    }


def main() -> None:
    torch.set_num_threads(NUM_THREADS)
    torch.manual_seed(SEED)

    print("Phase 10 final evaluation - inspecting inputs")
    if not BEST_CHECKPOINT.is_file():
        raise SystemExit(f"Missing checkpoint: {BEST_CHECKPOINT}")
    for rel_path, expected in EXPECTED_INPUT_HASHES.items():
        actual = sha256(PROJECT_ROOT / rel_path)
        if expected is not None and actual != expected:
            raise SystemExit(f"Input hash mismatch for {rel_path}: expected {expected}, got {actual}")
    input_hashes_before = {rel: sha256(PROJECT_ROOT / rel) for rel in EXPECTED_INPUT_HASHES}

    # ------------------------------------------------------------------
    # 1. Inspect vocabularies and special tokens
    # ------------------------------------------------------------------
    vocab_en_doc = load_json(VOCAB_EN)
    vocab_ur_doc = load_json(VOCAB_UR)
    vocab_checks: dict[str, Any] = {}
    for name, doc in (("en", vocab_en_doc), ("ur", vocab_ur_doc)):
        token_to_id = doc["token_to_id"]
        id_to_token = doc["id_to_token"]
        size = int(doc["vocabulary_size"])
        if size != len(token_to_id) or size != len(id_to_token):
            raise SystemExit(f"{name} vocabulary size mismatch")
        if any(id_to_token[int(idx)] != token for token, idx in token_to_id.items()):
            raise SystemExit(f"{name} vocabulary token/id mapping is inconsistent")
        reserved = {tok: int(doc["reserved_tokens"][tok]) for tok in ("<PAD>", "<UNK>", "<SOS>", "<EOS>")}
        for tok, idx in reserved.items():
            if int(token_to_id[tok]) != idx or id_to_token[idx] != tok:
                raise SystemExit(f"{name} reserved token mismatch for {tok}")
        vocab_checks[name] = {
            "path": str((VOCAB_EN if name == "en" else VOCAB_UR).relative_to(PROJECT_ROOT)),
            "vocabulary_size": size,
            "reserved_tokens": reserved,
            "trained_on_split": doc.get("trained_on_split"),
            "trained_on_rows": doc.get("trained_on_rows"),
        }
    if vocab_checks["en"]["reserved_tokens"] != vocab_checks["ur"]["reserved_tokens"]:
        raise SystemExit("English and Urdu reserved token IDs differ")
    reserved = vocab_checks["en"]["reserved_tokens"]
    pad_id, unk_id, sos_id, eos_id = (
        reserved["<PAD>"],
        reserved["<UNK>"],
        reserved["<SOS>"],
        reserved["<EOS>"],
    )
    en_vocab_size = vocab_checks["en"]["vocabulary_size"]
    ur_vocab_size = vocab_checks["ur"]["vocabulary_size"]
    ur_id_to_token: list[str] = vocab_ur_doc["id_to_token"]
    for expected_id, expected_token in ((pad_id, "<PAD>"), (unk_id, "<UNK>"), (sos_id, "<SOS>"), (eos_id, "<EOS>")):
        if ur_id_to_token[expected_id] != expected_token:
            raise SystemExit("Urdu id_to_token reserved mismatch")

    model_yaml = yaml.safe_load(MODEL_CONFIG_PATH.read_text(encoding="utf-8"))
    training_yaml = yaml.safe_load(TRAINING_CONFIG_PATH.read_text(encoding="utf-8"))
    config_reserved = {
        "<PAD>": int(training_yaml["special_tokens"]["pad_id"]),
        "<UNK>": int(training_yaml["special_tokens"]["unk_id"]),
        "<SOS>": int(training_yaml["special_tokens"]["sos_id"]),
        "<EOS>": int(training_yaml["special_tokens"]["eos_id"]),
    }
    if reserved != config_reserved:
        raise SystemExit("Vocabulary reserved IDs do not match configs/training.yaml")

    # ------------------------------------------------------------------
    # 2. Inspect checkpoint and verify it is the Epoch 4 best model
    # ------------------------------------------------------------------
    checkpoint = torch.load(BEST_CHECKPOINT, map_location="cpu", weights_only=False)
    required_keys = {
        "epoch",
        "best_val_loss",
        "model_state_dict",
        "optimizer_state_dict",
        "model_config",
        "training_config",
        "special_tokens",
        "vocab_sizes",
        "metrics",
    }
    missing_keys = required_keys - set(checkpoint)
    if missing_keys:
        raise SystemExit(f"Checkpoint missing keys: {sorted(missing_keys)}")
    if int(checkpoint["epoch"]) != EXPECTED_BEST_CHECKPOINT_EPOCH:
        raise SystemExit(f"Best checkpoint epoch is {checkpoint['epoch']}, expected {EXPECTED_BEST_CHECKPOINT_EPOCH}")
    if int(checkpoint["metrics"]["epoch"]) != EXPECTED_BEST_CHECKPOINT_EPOCH:
        raise SystemExit("Checkpoint metrics epoch does not match checkpoint epoch")
    if not math.isclose(
        float(checkpoint["best_val_loss"]),
        EXPECTED_BEST_VAL_LOSS,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise SystemExit("Checkpoint best_val_loss does not match the recorded Epoch 4 best validation loss")
    if not math.isclose(
        float(checkpoint["metrics"]["validation_loss"]),
        EXPECTED_BEST_VAL_LOSS,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise SystemExit("Checkpoint Epoch 4 validation loss mismatch")
    checkpoint_reserved = {
        "<PAD>": int(checkpoint["special_tokens"]["pad_id"]),
        "<UNK>": int(checkpoint["special_tokens"]["unk_id"]),
        "<SOS>": int(checkpoint["special_tokens"]["sos_id"]),
        "<EOS>": int(checkpoint["special_tokens"]["eos_id"]),
    }
    if checkpoint_reserved != reserved:
        raise SystemExit("Checkpoint special tokens do not match vocabularies")
    if checkpoint["vocab_sizes"] != {"en": en_vocab_size, "ur": ur_vocab_size}:
        raise SystemExit("Checkpoint vocabulary sizes do not match vocabulary files")
    checkpoint_model_cfg = dict(checkpoint["model_config"])
    if checkpoint_model_cfg != dict(training_yaml["model"]):
        raise SystemExit("Checkpoint model_config differs from configs/training.yaml model section")
    if checkpoint_model_cfg != dict(model_yaml["model"]):
        raise SystemExit("Checkpoint model_config differs from configs/model.yaml model section")
    if checkpoint_model_cfg.get("attention") != "bahdanau":
        raise SystemExit("Unexpected attention mechanism in checkpoint")

    # Confirm checkpoint is the best row in training history (validation-only selection).
    with HISTORY_CSV.open(encoding="utf-8", newline="") as handle:
        history_rows = list(csv.DictReader(handle))
    best_history_row = min(history_rows, key=lambda row: float(row["validation_loss"]))
    if int(best_history_row["epoch"]) != EXPECTED_BEST_CHECKPOINT_EPOCH:
        raise SystemExit("Training history best epoch is not Epoch 4")
    if not math.isclose(
        float(best_history_row["validation_loss"]), EXPECTED_BEST_VAL_LOSS, rel_tol=0.0, abs_tol=1e-12
    ):
        raise SystemExit("Training history best validation loss mismatch")

    optimizer_steps_in_checkpoint: list[int] = []
    for state in checkpoint["optimizer_state_dict"].get("state", {}).values():
        if "step" in state:
            step = state["step"]
            optimizer_steps_in_checkpoint.append(int(step.item()) if torch.is_tensor(step) else int(step))

    model = Seq2Seq(
        source_vocab_size=en_vocab_size,
        target_vocab_size=ur_vocab_size,
        embedding_dim=int(checkpoint_model_cfg["embedding_dim"]),
        hidden_dim=int(checkpoint_model_cfg["hidden_dim"]),
        num_layers=int(checkpoint_model_cfg["num_layers"]),
        dropout=float(checkpoint_model_cfg["dropout"]),
        attention_dim=int(checkpoint_model_cfg["attention_dim"]),
        pad_id=pad_id,
        unk_id=unk_id,
        sos_id=sos_id,
        eos_id=eos_id,
        teacher_forcing_ratio=float(training_yaml["training"]["teacher_forcing"]["end_ratio"]),
    )
    state_dict_load = model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    if state_dict_load.missing_keys or state_dict_load.unexpected_keys:
        raise SystemExit("State dict loading reported missing/unexpected keys")
    model.eval()
    total_params = sum(p.numel() for p in model.parameters())
    model_sd_checksum_before = state_dict_checksum(model.state_dict())
    checkpoint_sd_checksum = state_dict_checksum(checkpoint["model_state_dict"])
    if model_sd_checksum_before != checkpoint_sd_checksum:
        raise SystemExit("Loaded model state differs from checkpoint state")

    # ------------------------------------------------------------------
    # 3. Inspect test dataset and align test.csv with tokenized_test.jsonl
    # ------------------------------------------------------------------
    with TEST_CSV.open(encoding="utf-8", newline="") as handle:
        test_rows = list(csv.DictReader(handle))
    with TEST_JSONL.open(encoding="utf-8") as handle:
        test_records = [json.loads(line) for line in handle if line.strip()]
    if len(test_rows) != EXPECTED_TEST_ROWS or len(test_records) != EXPECTED_TEST_ROWS:
        raise SystemExit(
            f"Expected {EXPECTED_TEST_ROWS} test records, found csv={len(test_rows)}, jsonl={len(test_records)}"
        )
    if [int(r["original_line_id"]) for r in test_rows] != [int(r["original_line_id"]) for r in test_records]:
        raise SystemExit("test.csv and tokenized_test.jsonl original_line_id order differ")

    vocab_en_to_id = vocab_en_doc["token_to_id"]
    vocab_ur_to_id = vocab_ur_doc["token_to_id"]
    for index, (csv_row, token_row) in enumerate(zip(test_rows, test_records)):
        if int(csv_row["original_line_id"]) != int(token_row["original_line_id"]):
            raise SystemExit(f"ID mismatch at test index {index}")
        en_tokens = token_row["english_tokens"]
        ur_tokens = token_row["urdu_tokens"]
        en_ids = token_row["english_ids"]
        ur_ids = token_row["urdu_ids"]
        if len(en_tokens) != len(en_ids):
            raise SystemExit(f"English token/id length mismatch at test index {index}")
        if len(ur_tokens) + 2 != len(ur_ids):
            raise SystemExit(f"Urdu token/id length mismatch at test index {index}")
        if ur_ids[0] != sos_id or ur_ids[-1] != eos_id:
            raise SystemExit(f"Urdu SOS/EOS mismatch at test index {index}")
        if any(tok_id == pad_id for tok_id in en_ids) or any(tok_id == pad_id for tok_id in ur_ids):
            raise SystemExit(f"Unexpected PAD token in unpadded test record {index}")
        for token, token_id in zip(en_tokens, en_ids):
            if int(vocab_en_to_id.get(token, unk_id)) != int(token_id):
                raise SystemExit(f"English token/id does not match vocabulary at test index {index}")
        for token, token_id in zip(ur_tokens, ur_ids[1:-1]):
            if int(vocab_ur_to_id.get(token, unk_id)) != int(token_id):
                raise SystemExit(f"Urdu token/id does not match vocabulary at test index {index}")
        if detokenize_urdu(ur_tokens) != csv_row["urdu_normalized"]:
            raise SystemExit(f"Urdu detokenization does not reconstruct normalized text at test index {index}")
        if "".join(csv_row["english_normalized"].split()) != "".join(en_tokens):
            raise SystemExit(f"English token coverage mismatch at test index {index}")
        if "".join(csv_row["urdu_normalized"].split()) != "".join(ur_tokens):
            raise SystemExit(f"Urdu token coverage mismatch at test index {index}")

    source_lengths_all = [len(r["english_ids"]) for r in test_records]
    target_lengths_all = [len(r["urdu_ids"]) - 2 for r in test_records]
    total_source_tokens = sum(source_lengths_all)
    total_reference_tokens = sum(target_lengths_all)
    total_target_ids = sum(len(r["urdu_ids"]) for r in test_records)
    source_unk_ids_all = [tok_id for r in test_records for tok_id in r["english_ids"] if tok_id == unk_id]
    reference_unk_ids_all = [tok_id for r in test_records for tok_id in r["urdu_ids"][1:-1] if tok_id == unk_id]
    if total_source_tokens != 9576 or total_target_ids != 17333:
        raise SystemExit("Unexpected test token totals; test file may have changed")

    print(
        f"Validated Epoch {checkpoint['epoch']} best checkpoint (val loss {float(checkpoint['best_val_loss']):.10f}), "
        f"{len(test_rows)} test records, vocabularies and special IDs {reserved}."
    )

    # ------------------------------------------------------------------
    # 4. Teacher-forced diagnostic pass (validation-style test scoring)
    # ------------------------------------------------------------------
    criterion = nn.CrossEntropyLoss(ignore_index=pad_id)
    test_loader = build_dataloader(
        TEST_JSONL,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pad_id=pad_id,
        seed=SEED,
    )
    teacher_per_row_accuracy: list[float] = []
    teacher_total_loss_sum = 0.0
    teacher_total_valid_tokens = 0
    teacher_total_correct = 0
    teacher_batches = 0
    mem_start = memory_snapshot()
    peak_process_rss = mem_start["process_rss_mb"] or 0.0
    min_system_available = mem_start["system_available_mb"]
    system_total_mb = mem_start["system_total_mb"]

    def update_memory() -> None:
        nonlocal peak_process_rss, min_system_available, system_total_mb
        snap = memory_snapshot()
        if snap["process_rss_mb"] is not None:
            peak_process_rss = max(peak_process_rss, float(snap["process_rss_mb"]))
        if snap["system_available_mb"] is not None:
            min_system_available = (
                float(snap["system_available_mb"])
                if min_system_available is None
                else min(float(min_system_available), float(snap["system_available_mb"]))
            )
        if snap["system_total_mb"] is not None:
            system_total_mb = float(snap["system_total_mb"])

    teacher_start = time.perf_counter()
    row_offset = 0
    with torch.no_grad():
        for batch in test_loader:
            batch_ids = [int(v) for v in batch["original_line_id"].tolist()]
            expected_ids = [int(r["original_line_id"]) for r in test_records[row_offset : row_offset + len(batch_ids)]]
            if batch_ids != expected_ids:
                raise SystemExit("DataLoader order does not match test record order")
            source_ids = batch["source_ids"].to("cpu")
            source_lengths = batch["source_lengths"].to("cpu")
            source_mask = batch["source_mask"].to("cpu")
            target_ids = batch["target_ids"].to("cpu")
            logits, _ = model(
                source_ids,
                source_lengths,
                target_ids,
                source_mask=source_mask,
                teacher_forcing_ratio=1.0,
            )
            gold_targets = target_ids[:, 1:]
            valid_mask = gold_targets != pad_id
            valid_tokens = int(valid_mask.sum().item())
            if valid_tokens <= 0:
                raise RuntimeError("Test batch has no non-padding target tokens")
            if not torch.isfinite(logits).all():
                raise RuntimeError("Non-finite test logits encountered")
            loss = criterion(logits.reshape(-1, logits.size(-1)), gold_targets.reshape(-1))
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite test loss encountered")
            predictions = logits.argmax(dim=-1)
            correct_per_row = ((predictions == gold_targets) & valid_mask).sum(dim=1)
            valid_per_row = valid_mask.sum(dim=1)
            for correct_count, valid_count in zip(correct_per_row.tolist(), valid_per_row.tolist()):
                teacher_per_row_accuracy.append(100.0 * correct_count / valid_count)
            total_correct = int(correct_per_row.sum().item())
            teacher_total_loss_sum += float(loss.item()) * valid_tokens
            teacher_total_valid_tokens += valid_tokens
            teacher_total_correct += total_correct
            teacher_batches += 1
            row_offset += len(batch_ids)
            update_memory()
    teacher_duration = time.perf_counter() - teacher_start
    if row_offset != EXPECTED_TEST_ROWS or len(teacher_per_row_accuracy) != EXPECTED_TEST_ROWS:
        raise SystemExit("Teacher-forced pass did not process exactly 2,380 test records")
    teacher_loss = teacher_total_loss_sum / teacher_total_valid_tokens
    teacher_accuracy = teacher_total_correct / teacher_total_valid_tokens
    teacher_perplexity = math.exp(teacher_loss)
    if not math.isfinite(teacher_loss):
        raise SystemExit("Non-finite test loss")
    print(
        f"Teacher-forced test pass: loss={teacher_loss:.6f}, token acc={100.0 * teacher_accuracy:.2f}%, "
        f"tokens={teacher_total_valid_tokens}, time={teacher_duration:.2f}s"
    )

    # ------------------------------------------------------------------
    # 5. Greedy autoregressive decoding pass
    # ------------------------------------------------------------------
    max_steps = min(MAX_DECODE_STEPS, int(model_yaml.get("inference", {}).get("max_decode_steps", MAX_DECODE_STEPS)))
    if max_steps != MAX_DECODE_STEPS:
        raise SystemExit(f"Unexpected max_decode_steps={max_steps}; expected {MAX_DECODE_STEPS} from configs/model.yaml")

    decode_start = time.perf_counter()
    raw_generated: list[tuple[int, list[int]]] = []
    row_offset = 0
    with torch.no_grad():
        for batch in test_loader:
            batch_ids = [int(v) for v in batch["original_line_id"].tolist()]
            expected_ids = [int(r["original_line_id"]) for r in test_records[row_offset : row_offset + len(batch_ids)]]
            if batch_ids != expected_ids:
                raise SystemExit("DataLoader order changed during decoding")
            source_ids = batch["source_ids"].to("cpu")
            source_lengths = batch["source_lengths"].to("cpu")
            source_mask = batch["source_mask"].to("cpu")
            generated = model.greedy_decode(
                source_ids,
                source_lengths,
                source_mask=source_mask,
                max_steps=max_steps,
                bos_id=sos_id,
                eos_id=eos_id,
            )
            if generated.dim() != 2 or generated.size(0) != len(batch_ids) or generated.size(1) > max_steps:
                raise RuntimeError("Unexpected greedy_decode output shape")
            if generated.numel() and (int(generated.min()) < 0 or int(generated.max()) >= ur_vocab_size):
                raise RuntimeError("Generated token ID outside Urdu vocabulary")
            for token_row in generated.tolist():
                raw_generated.append((row_offset, [int(x) for x in token_row]))
                row_offset += 1
            update_memory()
    decode_duration = time.perf_counter() - decode_start
    if len(raw_generated) != EXPECTED_TEST_ROWS:
        raise SystemExit("Greedy decoding did not process exactly 2,380 test records")
    print(f"Greedy decoding pass: {len(raw_generated)} sequences, time={decode_duration:.2f}s")

    # ------------------------------------------------------------------
    # 6. Parse outputs, compute per-example diagnostics and sentence scores
    # ------------------------------------------------------------------
    reserved_ids = {pad_id, unk_id, sos_id, eos_id}
    results: list[dict[str, Any]] = []
    for index, ((_, generated_ids), csv_row, token_row) in enumerate(
        zip(raw_generated, test_rows, test_records)
    ):
        eos_positions = [pos for pos, token_id in enumerate(generated_ids) if token_id == eos_id]
        emitted_eos = bool(eos_positions)
        eos_step = eos_positions[0] + 1 if emitted_eos else None
        before_eos = generated_ids[: eos_positions[0]] if emitted_eos else generated_ids
        max_length_reached = (not emitted_eos) and len(generated_ids) >= max_steps
        pad_count = before_eos.count(pad_id)
        unk_count = before_eos.count(unk_id)
        sos_count = before_eos.count(sos_id)
        normal_ids = [token_id for token_id in before_eos if token_id not in reserved_ids]
        predicted_tokens = [ur_id_to_token[token_id] for token_id in normal_ids]
        predicted_urdu = detokenize_urdu(predicted_tokens)
        actual_reference = csv_row["urdu"]
        normalized_reference = csv_row["urdu_normalized"]
        reference_tokens = token_row["urdu_tokens"]
        exact_match = predicted_tokens == reference_tokens
        token_f1 = multiset_token_f1(predicted_tokens, reference_tokens)
        sentence_chrf = (
            0.0
            if not predicted_urdu
            else float(sacrebleu.sentence_chrf(predicted_urdu, [normalized_reference]).score)
        )
        classification = classify(exact_match, token_f1)
        reference_length = len(reference_tokens)
        generated_steps_before_eos = len(before_eos)
        predicted_token_count = len(predicted_tokens)
        length_ratio = generated_steps_before_eos / reference_length if reference_length else 0.0
        premature_eos = emitted_eos and generated_steps_before_eos < reference_length
        empty_prediction = emitted_eos and generated_steps_before_eos == 0
        word_tokens = [tok for tok in predicted_tokens if any(is_word_char(ch) for ch in tok)]
        adjacent_repeat_count = sum(
            1 for i in range(1, len(word_tokens)) if word_tokens[i] == word_tokens[i - 1]
        )
        word_freq = Counter(word_tokens)
        max_word_repeat_count = max(word_freq.values()) if word_freq else 0
        source_unk_count = token_row["english_ids"].count(unk_id)
        reference_unk_count = token_row["urdu_ids"][1:-1].count(unk_id)
        trimmed_generated_ids = (
            generated_ids[: eos_positions[0] + 1] if emitted_eos else generated_ids
        )
        if reference_length <= 5:
            length_bucket = "short"
        elif reference_length <= 9:
            length_bucket = "medium"
        else:
            length_bucket = "long"
        results.append(
            {
                "test_index": index,
                "original_line_id": int(csv_row["original_line_id"]),
                "english": csv_row["english"],
                "english_normalized": csv_row["english_normalized"],
                "reference_urdu": actual_reference,
                "reference_urdu_normalized": normalized_reference,
                "predicted_urdu": predicted_urdu,
                "reference_tokens": reference_tokens,
                "predicted_tokens": predicted_tokens,
                "reference_token_count": reference_length,
                "predicted_token_count": predicted_token_count,
                "generated_steps_before_eos": generated_steps_before_eos,
                "length_ratio": length_ratio,
                "teacher_forced_token_accuracy_pct": teacher_per_row_accuracy[index],
                "exact_match": exact_match,
                "token_f1": token_f1,
                "sentence_chrf": sentence_chrf,
                "classification": classification,
                "emitted_eos": emitted_eos,
                "eos_step": eos_step,
                "premature_eos": premature_eos,
                "empty_prediction": empty_prediction,
                "max_length_reached": max_length_reached,
                "predicted_unk_count": unk_count,
                "predicted_pad_count": pad_count,
                "predicted_sos_count": sos_count,
                "source_unk_count": source_unk_count,
                "reference_unk_count": reference_unk_count,
                "adjacent_repeat_count": adjacent_repeat_count,
                "max_word_repeat_count": max_word_repeat_count,
                "length_bucket": length_bucket,
                "generated_ids": trimmed_generated_ids,
            }
        )

    # ------------------------------------------------------------------
    # 7. Corpus metrics with SacreBLEU (compute twice to confirm reproducibility)
    # ------------------------------------------------------------------
    hypotheses = [r["predicted_urdu"] for r in results]
    references = [r["reference_urdu_normalized"] for r in results]
    bleu_metric = sacrebleu.metrics.BLEU()
    bleu_score = bleu_metric.corpus_score(hypotheses, [references])
    bleu_signature = str(bleu_metric.get_signature())
    bleu_score_repeat = sacrebleu.metrics.BLEU().corpus_score(hypotheses, [references]).score
    chrf_metric = sacrebleu.metrics.CHRF()
    chrf_score = chrf_metric.corpus_score(hypotheses, [references])
    chrf_signature = str(chrf_metric.get_signature())
    chrf_score_repeat = sacrebleu.metrics.CHRF().corpus_score(hypotheses, [references]).score
    if bleu_score.score != bleu_score_repeat or chrf_score.score != chrf_score_repeat:
        raise SystemExit("BLEU/chrF recomputation was not reproducible")
    print(
        f"Autoregressive corpus BLEU = {bleu_score.score:.4f} ({bleu_signature}); "
        f"chrF = {chrf_score.score:.4f} ({chrf_signature})"
    )

    # ------------------------------------------------------------------
    # 8. Aggregate error analysis and write test_predictions.csv
    # ------------------------------------------------------------------
    pred_columns = [
        "test_index",
        "original_line_id",
        "english",
        "english_normalized",
        "reference_urdu",
        "reference_urdu_normalized",
        "predicted_urdu",
        "reference_token_count",
        "predicted_token_count",
        "generated_steps_before_eos",
        "length_ratio",
        "length_bucket",
        "teacher_forced_token_accuracy_pct",
        "exact_match",
        "token_f1",
        "sentence_chrf",
        "classification",
        "emitted_eos",
        "eos_step",
        "premature_eos",
        "empty_prediction",
        "max_length_reached",
        "predicted_unk_count",
        "predicted_pad_count",
        "predicted_sos_count",
        "source_unk_count",
        "reference_unk_count",
        "adjacent_repeat_count",
        "max_word_repeat_count",
        "reference_tokens",
        "predicted_tokens",
        "generated_ids",
    ]
    PREDICTIONS_CSV.parent.mkdir(parents=True, exist_ok=True)
    with PREDICTIONS_CSV.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=pred_columns, extrasaction="ignore")
        writer.writeheader()
        for r in results:
            row = dict(r)
            row["reference_tokens"] = " ".join(r["reference_tokens"])
            row["predicted_tokens"] = " ".join(r["predicted_tokens"])
            row["generated_ids"] = " ".join(str(x) for x in r["generated_ids"])
            row["exact_match"] = int(r["exact_match"])
            row["emitted_eos"] = int(r["emitted_eos"])
            row["premature_eos"] = int(r["premature_eos"])
            row["empty_prediction"] = int(r["empty_prediction"])
            row["max_length_reached"] = int(r["max_length_reached"])
            row["token_f1"] = f"{r['token_f1']:.6f}"
            row["sentence_chrf"] = f"{r['sentence_chrf']:.4f}"
            row["length_ratio"] = f"{r['length_ratio']:.6f}"
            row["teacher_forced_token_accuracy_pct"] = f"{r['teacher_forced_token_accuracy_pct']:.4f}"
            row["eos_step"] = "" if r["eos_step"] is None else r["eos_step"]
            writer.writerow(row)

    classification_counts = Counter(r["classification"] for r in results)
    total = len(results)
    emitted_eos_count = sum(1 for r in results if r["emitted_eos"])
    premature_eos_count = sum(1 for r in results if r["premature_eos"])
    empty_prediction_count = sum(1 for r in results if r["empty_prediction"])
    max_length_count = sum(1 for r in results if r["max_length_reached"])
    predicted_unk_total = sum(r["predicted_unk_count"] for r in results)
    predicted_unk_sentences = sum(1 for r in results if r["predicted_unk_count"] > 0)
    predicted_pad_total = sum(r["predicted_pad_count"] for r in results)
    predicted_sos_total = sum(r["predicted_sos_count"] for r in results)
    source_unk_sentences = sum(1 for r in results if r["source_unk_count"] > 0)
    reference_unk_sentences = sum(1 for r in results if r["reference_unk_count"] > 0)
    adjacent_repeat_sentences = sum(1 for r in results if r["adjacent_repeat_count"] > 0)
    adjacent_repeat_occurrences = sum(r["adjacent_repeat_count"] for r in results)
    three_plus_repeat_sentences = sum(1 for r in results if r["max_word_repeat_count"] >= 3)
    shorter_count = sum(1 for r in results if r["generated_steps_before_eos"] < r["reference_token_count"])
    equal_count = sum(1 for r in results if r["generated_steps_before_eos"] == r["reference_token_count"])
    longer_count = sum(1 for r in results if r["generated_steps_before_eos"] > r["reference_token_count"])
    token_f1_values = [r["token_f1"] for r in results]
    sentence_chrf_values = [r["sentence_chrf"] for r in results]
    st_chrf_values = [r["teacher_forced_token_accuracy_pct"] for r in results]

    # ------------------------------------------------------------------
    # 9. Write translation_examples.txt
    # ------------------------------------------------------------------
    examples_meta = {
        "checkpoint_path": "checkpoints/best_model.pt",
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "checkpoint_sha256": input_hashes_before["checkpoints/best_model.pt"],
    }
    examples_summary = write_examples(results, EXAMPLES_TXT, examples_meta)

    # ------------------------------------------------------------------
    # 10. Verify no weight changes and no input changes, then write metrics
    # ------------------------------------------------------------------
    model_sd_checksum_after = state_dict_checksum(model.state_dict())
    if model_sd_checksum_after != model_sd_checksum_before:
        raise SystemExit("Model weights changed during inference")
    if any(p.grad is not None for p in model.parameters()):
        raise SystemExit("Gradients were unexpectedly created during inference")
    if model.training:
        raise SystemExit("Model was not in eval mode at end of evaluation")
    input_hashes_after = {rel: sha256(PROJECT_ROOT / rel) for rel in EXPECTED_INPUT_HASHES}
    if input_hashes_after != input_hashes_before:
        raise SystemExit("An input/checkpoint file changed during evaluation")
    if any(not torch.equal(
        checkpoint["model_state_dict"][key].cpu(), value.detach().cpu()
    ) for key, value in model.state_dict().items()):
        raise SystemExit("In-memory model parameters differ from checkpoint")

    # Validate displayed predictions contain no reserved token strings.
    special_strings = ("<PAD>", "<UNK>", "<SOS>", "<EOS>")
    leaked = [r["original_line_id"] for r in results if any(s in r["predicted_urdu"] for s in special_strings)]
    if leaked:
        raise SystemExit(f"Special token strings leaked into displayed predictions: {leaked[:5]}")

    mem_end = memory_snapshot()
    peak_process_rss = max(peak_process_rss, resource_peak_rss_mb())
    metrics: dict[str, Any] = {
        "phase": "Phase 10 — Final Model Evaluation",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "torch_cuda_available": bool(torch.cuda.is_available()),
            "sacrebleu": sacrebleu.__version__,
            "device": "cpu",
            "cpu_only_execution": True,
            "torch_num_threads": torch.get_num_threads(),
            "seed": SEED,
        },
        "checkpoint": {
            "path": "checkpoints/best_model.pt",
            "sha256": input_hashes_before["checkpoints/best_model.pt"],
            "epoch": int(checkpoint["epoch"]),
            "best_val_loss": float(checkpoint["best_val_loss"]),
            "metrics_epoch": int(checkpoint["metrics"]["epoch"]),
            "validation_epoch4_loss": float(checkpoint["metrics"]["validation_loss"]),
            "validation_epoch4_accuracy_pct": float(checkpoint["metrics"]["validation_accuracy_pct"]),
            "model_config": checkpoint_model_cfg,
            "training_config": checkpoint["training_config"],
            "special_tokens": checkpoint_reserved,
            "vocab_sizes": checkpoint["vocab_sizes"],
            "total_parameters": int(total_params),
            "optimizer_step_in_file": sorted(set(optimizer_steps_in_checkpoint)),
            "state_dict_checksum": checkpoint_sd_checksum,
            "file_unchanged": input_hashes_before["checkpoints/best_model.pt"] == input_hashes_after["checkpoints/best_model.pt"],
        },
        "vocabulary": {
            "en": vocab_checks["en"],
            "ur": vocab_checks["ur"],
        },
        "test_data": {
            "split_csv": "data/processed/splits/test.csv",
            "tokenized_jsonl": "data/processed/tokenized_test.jsonl",
            "sha256": {
                "split_csv": input_hashes_before["data/processed/splits/test.csv"],
                "tokenized_jsonl": input_hashes_before["data/processed/tokenized_test.jsonl"],
                "vocab_en": input_hashes_before["data/processed/vocab_en.json"],
                "vocab_ur": input_hashes_before["data/processed/vocab_ur.json"],
            },
            "records": total,
            "source_tokens": total_source_tokens,
            "target_ids_including_sos_eos": total_target_ids,
            "reference_tokens_excluding_sos_eos": total_reference_tokens,
            "teacher_forced_valid_target_tokens": teacher_total_valid_tokens,
            "source_length": distribution_summary([float(x) for x in source_lengths_all]),
            "reference_length": distribution_summary([float(x) for x in target_lengths_all]),
            "reference_length_buckets": {
                "short_1_to_5": sum(1 for x in target_lengths_all if x <= 5),
                "medium_6_to_9": sum(1 for x in target_lengths_all if 6 <= x <= 9),
                "long_10_plus": sum(1 for x in target_lengths_all if x >= 10),
            },
            "source_unk_tokens": len(source_unk_ids_all),
            "source_unk_token_rate_pct": 100.0 * len(source_unk_ids_all) / total_source_tokens,
            "source_unk_sentences": source_unk_sentences,
            "source_unk_sentence_rate_pct": 100.0 * source_unk_sentences / total,
            "reference_unk_tokens": len(reference_unk_ids_all),
            "reference_unk_token_rate_pct": 100.0 * len(reference_unk_ids_all) / total_reference_tokens,
            "reference_unk_sentences": reference_unk_sentences,
            "reference_unk_sentence_rate_pct": 100.0 * reference_unk_sentences / total,
        },
        "teacher_forced_diagnostic": {
            "description": (
                "Model in eval() mode, torch.no_grad(), full teacher forcing "
                "(teacher_forcing_ratio=1.0), CrossEntropyLoss(ignore_index=0) "
                "over all non-padding shifted target tokens (EOS included, PAD excluded)."
            ),
            "criterion": "CrossEntropyLoss(ignore_index=0)",
            "teacher_forcing_ratio": 1.0,
            "batches": teacher_batches,
            "valid_target_tokens": teacher_total_valid_tokens,
            "loss": teacher_loss,
            "perplexity": teacher_perplexity,
            "token_accuracy": teacher_accuracy,
            "token_accuracy_pct": 100.0 * teacher_accuracy,
            "correct_tokens": teacher_total_correct,
            "duration_seconds": teacher_duration,
            "per_sentence_token_accuracy_pct": distribution_summary(st_chrf_values),
        },
        "autoregressive_translation": {
            "description": (
                "Greedy autoregressive decoding (argmax at every decoder step, "
                "starting from SOS, stopping at EOS or max_steps). No teacher forcing."
            ),
            "decoding": "greedy",
            "max_decode_steps": max_steps,
            "batch_size": BATCH_SIZE,
            "duration_seconds": decode_duration,
            "hypotheses_with_empty_text": sum(1 for h in hypotheses if not h),
            "corpus_bleu": {
                "score": float(bleu_score.score),
                "signature": bleu_signature,
                "tool": "sacrebleu",
                "version": sacrebleu.__version__,
                "references": "urdu_normalized (one reference per hypothesis, test.csv order)",
                "reproducibility_check": "identical on immediate recomputation",
            },
            "corpus_chrf": {
                "score": float(chrf_score.score),
                "signature": chrf_signature,
                "tool": "sacrebleu",
                "version": sacrebleu.__version__,
                "references": "urdu_normalized (one reference per hypothesis, test.csv order)",
                "reproducibility_check": "identical on immediate recomputation",
            },
            "sentence_chrf": distribution_summary(sentence_chrf_values),
            "token_f1": distribution_summary(token_f1_values),
            "classification": {
                "definition": {
                    "correct": "Predicted token sequence exactly equals reference token sequence (excluding SOS/EOS/PAD).",
                    "partial": "Not exact match and multiset token F1 >= 0.30.",
                    "incorrect": "Not exact match and multiset token F1 < 0.30.",
                },
                "correct": {"count": classification_counts.get("correct", 0), "pct": 100.0 * classification_counts.get("correct", 0) / total},
                "partial": {"count": classification_counts.get("partial", 0), "pct": 100.0 * classification_counts.get("partial", 0) / total},
                "incorrect": {"count": classification_counts.get("incorrect", 0), "pct": 100.0 * classification_counts.get("incorrect", 0) / total},
                "by_length_bucket": {
                    bucket: {
                        cls: {
                            "count": sum(1 for r in results if r["length_bucket"] == bucket and r["classification"] == cls),
                            "pct": 100.0
                            * sum(1 for r in results if r["length_bucket"] == bucket and r["classification"] == cls)
                            / max(1, sum(1 for r in results if r["length_bucket"] == bucket)),
                        }
                        for cls in ("correct", "partial", "incorrect")
                    }
                    for bucket in ("short", "medium", "long")
                },
            },
            "lengths": {
                "predicted_display_tokens": distribution_summary([float(r["predicted_token_count"]) for r in results]),
                "generated_steps_before_eos": distribution_summary(
                    [float(r["generated_steps_before_eos"]) for r in results]
                ),
                "reference_tokens": distribution_summary([float(r["reference_token_count"]) for r in results]),
                "length_ratio_mean": statistics.fmean(r["length_ratio"] for r in results),
                "length_ratio_median": statistics.median(r["length_ratio"] for r in results),
                "shorter_than_reference": {"count": shorter_count, "pct": 100.0 * shorter_count / total},
                "equal_to_reference": {"count": equal_count, "pct": 100.0 * equal_count / total},
                "longer_than_reference": {"count": longer_count, "pct": 100.0 * longer_count / total},
            },
            "error_analysis": {
                "emitted_eos": {"count": emitted_eos_count, "pct": 100.0 * emitted_eos_count / total},
                "premature_eos_shorter_than_reference": {
                    "count": premature_eos_count,
                    "pct": 100.0 * premature_eos_count / total,
                },
                "empty_prediction_eos_first": {
                    "count": empty_prediction_count,
                    "pct": 100.0 * empty_prediction_count / total,
                },
                "max_length_reached_no_eos": {
                    "count": max_length_count,
                    "pct": 100.0 * max_length_count / total,
                },
                "predicted_unk": {
                    "tokens": predicted_unk_total,
                    "sentences": predicted_unk_sentences,
                    "sentence_pct": 100.0 * predicted_unk_sentences / total,
                },
                "predicted_pad_tokens": predicted_pad_total,
                "predicted_sos_tokens": predicted_sos_total,
                "source_unk": {
                    "tokens": len(source_unk_ids_all),
                    "sentences": source_unk_sentences,
                    "sentence_pct": 100.0 * source_unk_sentences / total,
                },
                "reference_unk": {
                    "tokens": len(reference_unk_ids_all),
                    "sentences": reference_unk_sentences,
                    "sentence_pct": 100.0 * reference_unk_sentences / total,
                },
                "adjacent_repeated_words": {
                    "occurrences": adjacent_repeat_occurrences,
                    "sentences": adjacent_repeat_sentences,
                    "sentence_pct": 100.0 * adjacent_repeat_sentences / total,
                    "sentences_with_any_word_repeated_3plus": three_plus_repeat_sentences,
                },
            },
        },
        "resources": {
            "process_peak_rss_mb": peak_process_rss,
            "resource_peak_rss_mb": resource_peak_rss_mb(),
            "system_available_start_mb": mem_start["system_available_mb"],
            "system_available_end_mb": mem_end["system_available_mb"],
            "min_system_available_mb": min_system_available,
            "system_total_mb": system_total_mb,
        },
        "translation_examples": {
            "path": "results/translation_examples.txt",
            **examples_summary,
        },
        "validation": {
            "checkpoint_is_epoch_4_best": True,
            "epoch4_best_val_loss": float(checkpoint["best_val_loss"]),
            "test_records_evaluated": total,
            "expected_test_records": EXPECTED_TEST_ROWS,
            "train_or_optimizer_updates": False,
            "model_weights_unchanged": model_sd_checksum_after == model_sd_checksum_before,
            "model_state_dict_checksum_before": model_sd_checksum_before,
            "model_state_dict_checksum_after": model_sd_checksum_after,
            "gradients_created": False,
            "model_eval_mode": not model.training,
            "torch_no_grad_used": True,
            "cuda_available": bool(torch.cuda.is_available()),
            "device": "cpu",
            "test_used_for_model_selection": False,
            "data_and_checkpoint_hashes_unchanged": input_hashes_before == input_hashes_after,
            "input_hashes_before": input_hashes_before,
            "input_hashes_after": input_hashes_after,
            "bleu_chrf_reproducible": True,
            "special_token_strings_in_displayed_predictions": 0,
            "reserved_ids_excluded_from_displayed_predictions": sorted(reserved_ids),
        },
    }
    METRICS_JSON.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("")
    print("Phase 10 evaluation complete")
    print(f"  Test records: {total}")
    print(f"  Teacher-forced test loss: {teacher_loss:.6f}; token accuracy: {100.0 * teacher_accuracy:.2f}%")
    print(f"  Greedy corpus BLEU: {bleu_score.score:.4f} ({bleu_signature})")
    print(f"  Greedy corpus chrF: {chrf_score.score:.4f} ({chrf_signature})")
    print(
        "  Classes: "
        f"correct={classification_counts.get('correct', 0)}, "
        f"partial={classification_counts.get('partial', 0)}, "
        f"incorrect={classification_counts.get('incorrect', 0)}"
    )
    print(
        "  Flags: "
        f"predicted_unk_tokens={predicted_unk_total}, predicted_unk_sentences={predicted_unk_sentences}, "
        f"premature_eos={premature_eos_count}, max_length={max_length_count}, "
        f"adjacent_repeat_sentences={adjacent_repeat_sentences}"
    )
    print(f"  Peak process RSS: {peak_process_rss:.2f} MiB; min system available: {min_system_available:.2f} MiB")
    print(f"  Outputs: {PREDICTIONS_CSV.relative_to(PROJECT_ROOT)}, {METRICS_JSON.relative_to(PROJECT_ROOT)}, {EXAMPLES_TXT.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
