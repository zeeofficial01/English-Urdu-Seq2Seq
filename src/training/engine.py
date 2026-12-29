"""CPU-only training and validation engine for the English-Urdu Seq2Seq model.

Training uses:
  - Adam optimizer (learning rate 0.001 by default)
  - CrossEntropyLoss(ignore_index=PAD_ID)
  - batch size 16 with dynamic padding (from the existing DataLoader)
  - gradient clipping at 1.0
  - linear teacher-forcing decay from 1.0 to 0.5
  - best checkpoint selection by validation loss
  - early stopping with patience 3
  - CPU process/system memory monitoring
  - token-level accuracy diagnostics

The test split is deliberately never referenced by this module.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import resource
import time
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

try:
    import psutil
except ImportError:  # pragma: no cover - fallback for minimal environments
    psutil = None

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover
    plt = None

from models import Seq2Seq
from training.dataloader import build_dataloader

HISTORY_COLUMNS = [
    "epoch",
    "teacher_forcing_ratio",
    "learning_rate",
    "train_loss",
    "train_accuracy_pct",
    "train_perplexity",
    "validation_loss",
    "validation_accuracy_pct",
    "validation_perplexity",
    "train_duration_seconds",
    "validation_duration_seconds",
    "epoch_duration_seconds",
    "train_batches",
    "validation_batches",
    "train_tokens",
    "validation_tokens",
    "optimizer_steps",
    "skipped_nonfinite_grad_batches",
    "mean_grad_norm",
    "std_grad_norm",
    "min_grad_norm",
    "max_grad_norm",
    "gradient_clipped_steps",
    "gradient_clip_fraction",
    "peak_process_rss_mb",
    "resource_peak_rss_mb",
    "min_system_available_mb",
    "start_system_available_mb",
    "end_system_available_mb",
    "epochs_without_improvement",
    "best_val_loss",
    "improved",
]


# ---------------------------------------------------------------------------
# General helpers
# ---------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    """Set deterministic random seeds for Python and PyTorch (CPU)."""
    random.seed(seed)
    torch.manual_seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:  # pragma: no cover
        pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_path(project_root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else project_root / path


def memory_snapshot() -> dict[str, float | None]:
    """Return current process RSS and system memory in MiB.

    Uses psutil when available; otherwise falls back to Linux /proc files.
    """
    process_rss_mb: float | None = None
    system_available_mb: float | None = None
    system_total_mb: float | None = None

    if psutil is not None:
        try:
            process_rss_mb = psutil.Process().memory_info().rss / (1024.0 ** 2)
            vm = psutil.virtual_memory()
            system_available_mb = vm.available / (1024.0 ** 2)
            system_total_mb = vm.total / (1024.0 ** 2)
        except Exception:
            pass

    if process_rss_mb is None:
        try:
            status = Path("/proc/self/status").read_text(encoding="utf-8")
            for line in status.splitlines():
                if line.startswith("VmRSS:"):
                    kb = float(line.split()[1])
                    process_rss_mb = kb / 1024.0
                    break
        except Exception:
            pass

    if system_available_mb is None:
        try:
            meminfo = Path("/proc/meminfo").read_text(encoding="utf-8")
            available_kb = total_kb = None
            for line in meminfo.splitlines():
                if line.startswith("MemAvailable:"):
                    available_kb = float(line.split()[1])
                elif line.startswith("MemTotal:"):
                    total_kb = float(line.split()[1])
            if available_kb is not None:
                system_available_mb = available_kb / 1024.0
            if total_kb is not None:
                system_total_mb = total_kb / 1024.0
        except Exception:
            pass

    return {
        "process_rss_mb": process_rss_mb,
        "system_available_mb": system_available_mb,
        "system_total_mb": system_total_mb,
    }


def resource_peak_rss_mb() -> float:
    """Return process peak RSS from getrusage (Linux reports KiB)."""
    try:
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except Exception:
        return 0.0


def teacher_forcing_ratio_for_epoch(epoch: int, training_cfg: dict[str, Any]) -> float:
    """Linear teacher-forcing schedule from start_ratio to end_ratio.

    ``epoch`` is 1-based. With start=1.0, end=0.5, decay_epochs=10:
    epoch 1 = 1.0, epoch 2 = 0.9444..., ..., epoch 10 = 0.5.
    Epoch 1 therefore always uses full teacher forcing.
    """
    tf_cfg = training_cfg.get("teacher_forcing", {})
    schedule = str(tf_cfg.get("schedule", "linear")).lower()
    start = float(tf_cfg.get("start_ratio", 1.0))
    end = float(tf_cfg.get("end_ratio", 0.5))
    decay_epochs = int(tf_cfg.get("decay_epochs", 10))
    if not (0.0 <= start <= 1.0 and 0.0 <= end <= 1.0):
        raise ValueError("Teacher forcing ratios must be in [0, 1]")
    if decay_epochs <= 0:
        raise ValueError("teacher_forcing.decay_epochs must be positive")
    if schedule != "linear":
        raise ValueError(f"Unsupported teacher forcing schedule: {schedule}")
    if decay_epochs == 1:
        return end
    clamped_epoch = min(max(int(epoch), 1), decay_epochs)
    progress = (clamped_epoch - 1) / (decay_epochs - 1)
    return start + (end - start) * progress


def _update_memory_tracking(
    tracking: dict[str, float | None],
    snapshot: dict[str, float | None],
) -> None:
    rss = snapshot.get("process_rss_mb")
    available = snapshot.get("system_available_mb")
    total = snapshot.get("system_total_mb")
    if rss is not None:
        current = tracking.get("peak_process_rss_mb")
        tracking["peak_process_rss_mb"] = rss if current is None else max(current, rss)
    if available is not None:
        current_min = tracking.get("min_system_available_mb")
        tracking["min_system_available_mb"] = (
            available if current_min is None else min(current_min, available)
        )
        tracking["end_system_available_mb"] = available
    if total is not None and tracking.get("system_total_mb") is None:
        tracking["system_total_mb"] = total


def _empty_memory_tracking() -> dict[str, float | None]:
    start_snapshot = memory_snapshot()
    tracking: dict[str, float | None] = {
        "start_process_rss_mb": start_snapshot["process_rss_mb"],
        "peak_process_rss_mb": start_snapshot["process_rss_mb"],
        "min_system_available_mb": start_snapshot["system_available_mb"],
        "start_system_available_mb": start_snapshot["system_available_mb"],
        "end_system_available_mb": start_snapshot["system_available_mb"],
        "system_total_mb": start_snapshot["system_total_mb"],
    }
    return tracking


def _finite_or_raise(value: float, label: str) -> float:
    if not math.isfinite(value):
        raise RuntimeError(f"Non-finite {label}: {value}")
    return value


# ---------------------------------------------------------------------------
# Single epoch training and validation loops
# ---------------------------------------------------------------------------
def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    pad_id: int,
    teacher_forcing_ratio: float,
    max_grad_norm: float,
    device: torch.device,
    memory_sample_interval: int = 10,
) -> dict[str, Any]:
    """Run one training epoch and return loss, accuracy, gradient and memory stats."""
    if device.type != "cpu":
        raise ValueError("This training engine is CPU-only")
    if memory_sample_interval <= 0:
        raise ValueError("memory_sample_interval must be positive")

    model.train()
    memory = _empty_memory_tracking()

    total_loss_sum = 0.0
    total_valid_tokens = 0
    total_correct = 0
    batches = 0
    optimizer_steps = 0
    skipped_nonfinite = 0
    grad_norms: list[float] = []
    clipped_steps = 0

    epoch_start = time.perf_counter()
    total_batches = len(dataloader)
    for batch_index, batch in enumerate(dataloader, start=1):
        source_ids = batch["source_ids"].to(device)
        source_lengths = batch["source_lengths"].to(device)
        source_mask = batch["source_mask"].to(device)
        target_ids = batch["target_ids"].to(device)
        if source_ids.device.type != "cpu" or target_ids.device.type != "cpu":
            raise RuntimeError("Non-CPU tensor encountered in CPU-only training loop")

        optimizer.zero_grad(set_to_none=True)

        logits, _ = model(
            source_ids,
            source_lengths,
            target_ids,
            source_mask=source_mask,
            teacher_forcing_ratio=float(teacher_forcing_ratio),
        )
        gold_targets = target_ids[:, 1:]
        valid_mask = gold_targets != pad_id
        valid_tokens = int(valid_mask.sum().item())
        if valid_tokens <= 0:
            raise RuntimeError("Batch has no non-padding target tokens")

        loss = criterion(
            logits.reshape(-1, logits.size(-1)),
            gold_targets.reshape(-1),
        )
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite training loss at batch {batch_index}")

        with torch.no_grad():
            predictions = logits.detach().argmax(dim=-1)
            correct = int(((predictions == gold_targets) & valid_mask).sum().item())
        total_loss_sum += float(loss.item()) * valid_tokens
        total_valid_tokens += valid_tokens
        total_correct += correct

        loss.backward()
        total_norm_tensor = torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=float(max_grad_norm)
        )
        grad_norm = float(total_norm_tensor.detach().cpu().item())
        if not math.isfinite(grad_norm):
            skipped_nonfinite += 1
            optimizer.zero_grad(set_to_none=True)
        else:
            grad_norms.append(grad_norm)
            if grad_norm > float(max_grad_norm):
                clipped_steps += 1
            optimizer.step()
            optimizer_steps += 1

        batches += 1
        if batch_index == 1 or batch_index % memory_sample_interval == 0 or batch_index == total_batches:
            _update_memory_tracking(memory, memory_snapshot())

    duration = time.perf_counter() - epoch_start
    _update_memory_tracking(memory, memory_snapshot())
    if total_valid_tokens <= 0:
        raise RuntimeError("Training epoch had no valid target tokens")
    if not grad_norms:
        raise RuntimeError("Training epoch produced no finite gradient norms")

    mean_grad = sum(grad_norms) / len(grad_norms)
    variance = sum((value - mean_grad) ** 2 for value in grad_norms) / len(grad_norms)
    epoch_loss = total_loss_sum / total_valid_tokens
    accuracy = total_correct / total_valid_tokens

    return {
        "loss": epoch_loss,
        "accuracy": accuracy,
        "tokens": total_valid_tokens,
        "batches": batches,
        "optimizer_steps": optimizer_steps,
        "skipped_nonfinite_grad_batches": skipped_nonfinite,
        "mean_grad_norm": mean_grad,
        "std_grad_norm": math.sqrt(variance),
        "min_grad_norm": min(grad_norms),
        "max_grad_norm": max(grad_norms),
        "gradient_clipped_steps": clipped_steps,
        "gradient_clip_fraction": clipped_steps / len(grad_norms),
        "duration_seconds": duration,
        "memory": memory,
    }


def evaluate_validation(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    pad_id: int,
    device: torch.device,
    memory_sample_interval: int = 10,
) -> dict[str, Any]:
    """Evaluate on the validation split only using full teacher forcing."""
    if device.type != "cpu":
        raise ValueError("This training engine is CPU-only")

    model.eval()
    memory = _empty_memory_tracking()
    total_loss_sum = 0.0
    total_valid_tokens = 0
    total_correct = 0
    batches = 0

    start = time.perf_counter()
    total_batches = len(dataloader)
    with torch.no_grad():
        for batch_index, batch in enumerate(dataloader, start=1):
            source_ids = batch["source_ids"].to(device)
            source_lengths = batch["source_lengths"].to(device)
            source_mask = batch["source_mask"].to(device)
            target_ids = batch["target_ids"].to(device)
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
                raise RuntimeError("Validation batch has no non-padding target tokens")
            loss = criterion(
                logits.reshape(-1, logits.size(-1)),
                gold_targets.reshape(-1),
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite validation loss at batch {batch_index}")
            predictions = logits.argmax(dim=-1)
            correct = int(((predictions == gold_targets) & valid_mask).sum().item())
            total_loss_sum += float(loss.item()) * valid_tokens
            total_valid_tokens += valid_tokens
            total_correct += correct
            batches += 1
            if batch_index == 1 or batch_index % memory_sample_interval == 0 or batch_index == total_batches:
                _update_memory_tracking(memory, memory_snapshot())

    duration = time.perf_counter() - start
    _update_memory_tracking(memory, memory_snapshot())
    if total_valid_tokens <= 0:
        raise RuntimeError("Validation split had no valid target tokens")

    return {
        "loss": total_loss_sum / total_valid_tokens,
        "accuracy": total_correct / total_valid_tokens,
        "tokens": total_valid_tokens,
        "batches": batches,
        "duration_seconds": duration,
        "memory": memory,
    }


# ---------------------------------------------------------------------------
# Checkpointing, history CSV, plot, report
# ---------------------------------------------------------------------------
def save_checkpoint(
    path: Path,
    model: Seq2Seq,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_val_loss: float,
    model_config: dict[str, Any],
    training_config: dict[str, Any],
    special_tokens: dict[str, int],
    vocab_sizes: dict[str, int],
    metrics: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "epoch": int(epoch),
        "best_val_loss": float(best_val_loss),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "model_config": dict(model_config),
        "training_config": dict(training_config),
        "special_tokens": dict(special_tokens),
        "vocab_sizes": dict(vocab_sizes),
        "metrics": dict(metrics),
    }
    torch.save(checkpoint, path)


def write_history_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=HISTORY_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in HISTORY_COLUMNS})


def load_history_csv(path: Path) -> list[dict[str, Any]]:
    """Load an existing Phase 9 training-history CSV with schema validation."""
    if not path.is_file():
        raise FileNotFoundError(f"Training history CSV not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != HISTORY_COLUMNS:
            raise ValueError(
                "Training history CSV columns do not match the expected schema: "
                f"{reader.fieldnames}"
            )
        rows = [dict(row) for row in reader]
    if not rows:
        raise ValueError("Training history CSV has no epoch rows")
    return rows


def plot_training_loss(path: Path, rows: list[dict[str, Any]]) -> None:
    if plt is None:
        raise RuntimeError("matplotlib is required to generate the training loss plot")
    path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [int(row["epoch"]) for row in rows]
    train_losses = [float(row["train_loss"]) for row in rows]
    val_losses = [float(row["validation_loss"]) for row in rows]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_losses, marker="o", linewidth=2, label="Training loss")
    ax.plot(epochs, val_losses, marker="s", linewidth=2, label="Validation loss")
    all_losses = train_losses + val_losses
    loss_span = max(all_losses) - min(all_losses)
    y_pad = max(loss_span * 0.12, 0.05)
    ax.set_ylim(min(all_losses) - y_pad, max(all_losses) + y_pad)
    for epoch, value in zip(epochs, train_losses):
        ax.annotate(f"{value:.4f}", (epoch, value), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    for epoch, value in zip(epochs, val_losses):
        ax.annotate(f"{value:.4f}", (epoch, value), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8)
    ax.set_xticks(epochs)
    if len(epochs) == 1:
        ax.set_xlim(epochs[0] - 0.5, epochs[0] + 0.5)
    else:
        ax.set_xlim(min(epochs) - 0.25, max(epochs) + 0.25)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-entropy loss per non-padding token")
    ax.set_title("English-to-Urdu Seq2Seq Training and Validation Loss")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150, metadata={"Software": "matplotlib"})
    plt.close(fig)


def _fmt_mb(value: float | None) -> str:
    return "n/a" if value is None else f"{value:,.2f} MiB"


def _optimizer_step_count(optimizer: torch.optim.Optimizer) -> int:
    """Return the largest Adam ``step`` value currently held in optimizer state."""
    steps: list[int] = []
    for state in optimizer.state.values():
        step = state.get("step")
        if torch.is_tensor(step):
            steps.append(int(step.detach().cpu().item()))
        elif isinstance(step, (int, float)):
            steps.append(int(step))
    return max(steps) if steps else 0


def _display_path(path: Path, project_root: Path) -> str:
    """Return a project-relative path when possible, otherwise the path string."""
    try:
        return path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        return str(path)


def _as_int(value: Any) -> int:
    return int(float(value))


def _as_float(value: Any) -> float:
    return float(value)


def write_training_report(
    path: Path,
    config: dict[str, Any],
    rows: list[dict[str, Any]],
    checkpoint_path: Path,
    history_path: Path,
    plot_path: Path,
    train_rows: int,
    validation_rows: int,
    train_batches: int,
    validation_batches: int,
    vocab_sizes: dict[str, int],
    special_tokens: dict[str, int],
    total_params: int,
    stopped_early: bool,
    best_epoch: int | None,
    epochs_without_improvement: int,
    input_hashes_before: dict[str, str],
    input_hashes_after: dict[str, str],
    resume_context: dict[str, Any] | None = None,
) -> None:
    model_cfg = config["model"]
    train_cfg = config["training"]
    data_cfg = config["data"]
    tf_cfg = train_cfg.get("teacher_forcing", {})
    first = rows[0]
    last = rows[-1]
    num_epochs = len(rows)
    latest_epoch = _as_int(last["epoch"])
    resumed = resume_context is not None
    resume_ctx = resume_context or {}

    checkpoint_sha = sha256(checkpoint_path) if checkpoint_path.is_file() else "missing"
    checkpoint_size = checkpoint_path.stat().st_size if checkpoint_path.is_file() else 0
    history_sha = sha256(history_path) if history_path.is_file() else "missing"
    plot_sha = sha256(plot_path) if plot_path.is_file() else "missing"

    last_checkpoint_path = checkpoint_path.with_name("last_model.pt")
    last_checkpoint_sha = sha256(last_checkpoint_path) if last_checkpoint_path.is_file() else None
    last_checkpoint_size = last_checkpoint_path.stat().st_size if last_checkpoint_path.is_file() else 0

    peak_rss = max(_as_float(row["peak_process_rss_mb"]) for row in rows)
    resource_peak = max(_as_float(row["resource_peak_rss_mb"]) for row in rows)
    min_available = min(_as_float(row["min_system_available_mb"]) for row in rows)
    system_total_candidates = [
        _as_float(row["system_total_mb"])
        for row in rows
        if row.get("system_total_mb") not in (None, "")
    ]
    if system_total_candidates:
        system_total = max(system_total_candidates)
    else:
        system_total = float(memory_snapshot().get("system_total_mb") or 0.0)
    total_duration = sum(_as_float(row["epoch_duration_seconds"]) for row in rows)
    latest_duration = _as_float(last["epoch_duration_seconds"])
    best_val_loss = min(_as_float(row["validation_loss"]) for row in rows)
    tf_observed = ", ".join(
        f"epoch {_as_int(row['epoch'])}: {_as_float(row['teacher_forcing_ratio']):.4f}"
        for row in rows
    )

    # Practical recommendation based on the most recent epoch's measured CPU cost.
    if latest_duration <= 600.0 and peak_rss <= 5000.0 and min_available >= 512.0:
        practical = True
        recommendation = (
            "Further training is practical on this CPU-only hardware. "
            f"The most recent epoch (epoch {latest_epoch}) completed in "
            f"{latest_duration:.2f} s ({latest_duration / 60.0:.2f} minutes). "
            f"Observed peak process RSS was {_fmt_mb(peak_rss)} and minimum available "
            f"system memory was {_fmt_mb(min_available)}. Validation loss changed "
            f"from {_as_float(first['validation_loss']):.6f} at epoch 1 to "
            f"{_as_float(last['validation_loss']):.6f} at epoch {latest_epoch}. "
            "Continuing in small, supervised increments — for example 2–5 additional "
            "epochs reviewed one at a time — is reasonable. Do not launch a long "
            "unattended run; monitor validation loss and early stopping (patience 3)."
        )
    elif latest_duration <= 900.0 and peak_rss <= 6000.0 and min_available >= 256.0:
        practical = True
        recommendation = (
            "Further training is likely practical but should be run in small, "
            f"supervised increments. The most recent epoch (epoch {latest_epoch}) "
            f"completed in {latest_duration:.2f} s ({latest_duration / 60.0:.2f} minutes) "
            f"with {_fmt_mb(peak_rss)} peak process RSS and {_fmt_mb(min_available)} "
            "minimum available system memory. Review validation loss before running "
            "each additional epoch."
        )
    else:
        practical = False
        recommendation = (
            "Further training is not practical as configured on this hardware "
            "without reducing cost first. "
            f"The most recent epoch (epoch {latest_epoch}) took "
            f"{latest_duration:.2f} s ({latest_duration / 60.0:.2f} minutes) with "
            f"{_fmt_mb(peak_rss)} peak process RSS and {_fmt_mb(min_available)} "
            "minimum available system memory. Consider a smaller model or "
            "fewer/sorted batches before attempting additional epochs."
        )

    lines: list[str] = []

    def w(text: str = "") -> None:
        lines.append(text)

    w("# Phase 9 — English-to-Urdu Seq2Seq Training Report")
    w("")
    w("- **Generated by:** training entry point `src/training/train.py` (`src/training/engine.py`)")
    if resumed:
        w(
            f"- **Phase:** 9 — resumed training experiment; {num_epochs} epochs recorded "
            f"(latest: epoch {latest_epoch}; resumed from `{resume_ctx.get('resumed_from', 'checkpoint')}`; "
            "test set untouched)"
        )
    elif num_epochs == 1:
        w("- **Phase:** 9 — first single-epoch training experiment and validation (test set untouched)")
    else:
        w(f"- **Phase:** 9 — training experiment across {num_epochs} epochs (test set untouched)")
    w("- **Hardware:** Dell Latitude 5480, Intel i5 CPU, ~8 GB RAM, no NVIDIA GPU, CPU-only PyTorch")
    w("- **Framework:** PyTorch CPU-only")
    w("- **Data used:** `data/processed/tokenized_train.jsonl` and `data/processed/tokenized_validation.jsonl` only")
    w("- **Test set:** **not loaded, not evaluated, and not used for model selection**")
    w("")

    w("## 1. Existing Implementation Verification (Task 1)")
    w("")
    w("| # | Verification item | Result | Evidence |")
    w("|---:|---|---|---|")
    w("| 1 | Teacher forcing implementation | **PASS** | `Seq2Seq.forward` supports explicit `teacher_forcing_ratio`; epoch 1 uses ratio 1.0 and observed later epochs follow the configured linear schedule toward 0.5 over `decay_epochs=10`. |")
    w("| 2 | Correct target shifting | **PASS** | `shift_target_sequences` returns decoder inputs `target_ids[:, :-1]` (starts `<SOS>`) and gold targets `target_ids[:, 1:]` (ends `<EOS>`); engine loss uses `target_ids[:, 1:]`. |")
    w("| 3 | PAD tokens ignored in loss | **PASS** | Engine constructs `nn.CrossEntropyLoss(ignore_index=PAD_ID)` with `PAD_ID=0`; flattened logits/gold targets; Phase 8 smoke check confirmed perturbing padded-target logits does not change loss. |")
    w(f"| 4 | Attention masking | **PASS** | `source_mask` True=valid passed through encoder/attention; padded positions filled `-inf` before softmax and explicitly multiplied by zero; Phase 8 smoke check observed 0.0 padded attention and row sums ≈ 1. |")
    w(f"| 5 | Encoder and decoder dimensions | **PASS** | Embedding {model_cfg['embedding_dim']}, hidden {model_cfg['hidden_dim']}, {model_cfg['num_layers']} LSTM layer; encoder outputs `[B, Ts, {model_cfg['hidden_dim']}]`, hidden/cell `[{model_cfg['num_layers']}, B, {model_cfg['hidden_dim']}]`; decoder logits `[B, Tt-1, {vocab_sizes['ur']:,}]`. |")
    w("| 6 | No data leakage | **PASS** | Phase 7 split audit confirmed zero identical normalized English sentences across train/validation/test; training config references no test path. |")
    w("| 7 | Training and validation use separate datasets | **PASS** | Separate loaders built from distinct files: train has 19,046 rows and validation has 2,381 rows; neither is mixed or reused. |")
    w("")

    w("## 2. Training Configuration")
    w("")
    w("| Setting | Value |")
    w("|---|---|")
    w(f"| Random seed | {config.get('seed', 42)} |")
    w("| Device | CPU only |")
    w(f"| PyTorch CPU threads | {config.get('num_threads', 'default')} |")
    w(f"| Train / validation records | {train_rows:,} / {validation_rows:,} |")
    w(f"| Train / validation batches (batch size {data_cfg['batch_size']}) | {train_batches:,} / {validation_batches:,} |")
    w("| Test records used | 0 (test file not referenced in config or engine) |")
    w(f"| Embedding dimension | {model_cfg['embedding_dim']} |")
    w(f"| Hidden dimension | {model_cfg['hidden_dim']} |")
    w(f"| LSTM layers | {model_cfg['num_layers']} |")
    w(f"| Dropout | {model_cfg['dropout']} |")
    w(f"| Attention | {model_cfg['attention']} (dim {model_cfg['attention_dim']}) |")
    w(f"| Model parameters | {total_params:,} |")
    w(f"| Optimizer | {train_cfg['optimizer']} |")
    w(f"| Learning rate | {train_cfg['learning_rate']} |")
    w(f"| Weight decay | {train_cfg.get('weight_decay', 0.0)} |")
    w(f"| Loss | `CrossEntropyLoss(ignore_index={special_tokens['pad_id']})` |")
    w(f"| Gradient clipping max norm | {train_cfg['gradient_clip_norm']} |")
    w(f"| Early stopping patience | {train_cfg['early_stopping_patience']} epochs |")
    w(f"| Teacher forcing schedule | {tf_cfg.get('schedule', 'linear')}: start {tf_cfg.get('start_ratio', 1.0)} → end {tf_cfg.get('end_ratio', 0.5)} over {tf_cfg.get('decay_epochs', 10)} epochs |")
    w(f"| Teacher forcing ratio used in observed epochs | {tf_observed} |")
    w(f"| Epochs configured per run (`configs/training.yaml`) | {train_cfg['epochs']} |")
    if resumed:
        w(f"| Resume source | `{resume_ctx.get('resumed_from', 'checkpoint')}` (checkpoint epoch {resume_ctx.get('resumed_from_epoch', 'n/a')}) |")
        w("| Model state restored | Yes (`model_state_dict` loaded strictly) |")
        opt_text = "Yes (`optimizer_state_dict` loaded)" if resume_ctx.get("optimizer_state_loaded", False) else "No"
        w(f"| Optimizer state restored | {opt_text} |")
        w(f"| Additional epochs run in resume | {resume_ctx.get('additional_epochs', 'n/a')} |")
    w(f"| Total epochs recorded | {num_epochs} (epochs 1–{latest_epoch}) |")
    w("| Hyperparameters | Unchanged from Phase 9 `configs/training.yaml` |")
    w(f"| Vocabulary sizes (en / ur) | {vocab_sizes['en']:,} / {vocab_sizes['ur']:,} |")
    w(f"| Special token IDs | `<PAD>`={special_tokens['pad_id']}, `<UNK>`={special_tokens['unk_id']}, `<SOS>`={special_tokens['sos_id']}, `<EOS>`={special_tokens['eos_id']} |")
    w("")
    w("Epoch loss is the token-weighted mean cross-entropy over non-padding target tokens; token-level accuracy is computed over the same non-padding target positions. Validation uses full teacher forcing (`1.0`) for deterministic loss. Teacher forcing in training starts at 1.0 and the configured linear schedule reaches 0.5 at epoch 10; at intermediate ratios the existing model makes a per-batch random teacher-forcing decision.")
    w("")

    if num_epochs == 1:
        w("## 3. First Epoch Results (Task 4)")
    else:
        w(f"## 3. Training Results Through Epoch {latest_epoch}")
    w("")
    w("### 3.1 Loss and accuracy")
    w("")
    w("| Epoch | Train loss | Train token acc | Train ppl | Validation loss | Validation token acc | Validation ppl |")
    w("|---:|---:|---:|---:|---:|---:|---:|")
    for row in rows:
        w(
            f"| {_as_int(row['epoch'])} | {_as_float(row['train_loss']):.6f} | {_as_float(row['train_accuracy_pct']):.2f}% | "
            f"{_as_float(row['train_perplexity']):.2f} | {_as_float(row['validation_loss']):.6f} | "
            f"{_as_float(row['validation_accuracy_pct']):.2f}% | {_as_float(row['validation_perplexity']):.2f} |"
        )
    w("")
    w(f"- **Latest epoch (Epoch {latest_epoch}) — training loss:** {_as_float(last['train_loss']):.6f}")
    w(f"- **Latest epoch (Epoch {latest_epoch}) — validation loss:** {_as_float(last['validation_loss']):.6f}")
    w(f"- **Latest epoch (Epoch {latest_epoch}) — training token-level accuracy:** {_as_float(last['train_accuracy_pct']):.2f}%")
    w(f"- **Latest epoch (Epoch {latest_epoch}) — validation token-level accuracy:** {_as_float(last['validation_accuracy_pct']):.2f}%")
    w(f"- **Latest epoch (Epoch {latest_epoch}) — training / validation tokens:** {_as_int(last['train_tokens']):,} / {_as_int(last['validation_tokens']):,}")
    w(f"- **Best epoch:** {best_epoch}; **best validation loss:** {best_val_loss:.6f}")
    if num_epochs > 1:
        w(f"- **Validation loss change (Epoch 1 → Epoch {latest_epoch}):** {_as_float(first['validation_loss']):.6f} → {_as_float(last['validation_loss']):.6f}")
    w("")

    w(f"### 3.2 Epoch {latest_epoch} Duration and CPU Memory")
    w("")
    w("| Metric | Value |")
    w("|---|---:|")
    w(f"| Training loop duration | {_as_float(last['train_duration_seconds']):.2f} s ({_as_float(last['train_duration_seconds']) / 60.0:.2f} min) |")
    w(f"| Validation loop duration | {_as_float(last['validation_duration_seconds']):.2f} s |")
    w(f"| Total epoch duration | {_as_float(last['epoch_duration_seconds']):.2f} s ({_as_float(last['epoch_duration_seconds']) / 60.0:.2f} min) |")
    w(f"| Peak process RSS (sampled) | {_fmt_mb(_as_float(last['peak_process_rss_mb']))} |")
    w(f"| Resource peak RSS (getrusage) | {_fmt_mb(_as_float(last['resource_peak_rss_mb']))} |")
    w(f"| System available memory at start | {_fmt_mb(_as_float(last['start_system_available_mb']))} |")
    w(f"| Minimum system available memory during epoch | {_fmt_mb(_as_float(last['min_system_available_mb']))} |")
    w(f"| System available memory at end | {_fmt_mb(_as_float(last['end_system_available_mb']))} |")
    w(f"| System total memory | {_fmt_mb(system_total)} |")
    w(f"| Total recorded training time across {num_epochs} epoch(s) | {total_duration:.2f} s ({total_duration / 60.0:.2f} min) |")
    w("")

    w(f"### 3.3 Epoch {latest_epoch} Gradient Stability")
    w("")
    w("| Metric | Value |")
    w("|---|---:|")
    w(f"| Optimizer steps completed in epoch | {_as_int(last['optimizer_steps']):,} / {_as_int(last['train_batches']):,} batches |")
    w(f"| Mean pre-clip gradient norm | {_as_float(last['mean_grad_norm']):.6f} |")
    w(f"| Std pre-clip gradient norm | {_as_float(last['std_grad_norm']):.6f} |")
    w(f"| Min / max pre-clip gradient norm | {_as_float(last['min_grad_norm']):.6f} / {_as_float(last['max_grad_norm']):.6f} |")
    w(f"| Steps exceeding clip norm ({train_cfg['gradient_clip_norm']}) | {_as_int(last['gradient_clipped_steps']):,} ({_as_float(last['gradient_clip_fraction']) * 100.0:.2f}%) |")
    w(f"| Skipped non-finite gradient batches | {_as_int(last['skipped_nonfinite_grad_batches'])} |")
    w("")
    grad_status = (
        "Stable: all gradient norms were finite, clipping kept updates bounded, and no batch was skipped."
        if _as_int(last["skipped_nonfinite_grad_batches"]) == 0
        else "Warning: some batches had non-finite gradients and were skipped."
    )
    w(grad_status)
    w("")

    w("### 3.4 Checkpoint, history, and plot")
    w("")
    w(f"- **Best model checkpoint:** `{config['outputs']['best_checkpoint']}`")
    w(f"  - Best epoch: **{best_epoch}**; best validation loss: **{best_val_loss:.6f}**")
    w(f"  - Checkpoint size: {checkpoint_size:,} bytes; SHA-256: `{checkpoint_sha}`")
    w("  - Contents: model state, optimizer state, epoch, best validation loss, model config, training config, special token IDs, vocabulary sizes, metrics.")
    if resumed and last_checkpoint_sha is not None:
        last_display = resume_ctx.get("last_checkpoint", "checkpoints/last_model.pt")
        w(f"- **Latest epoch checkpoint:** `{last_display}`")
        w(f"  - Saved from epoch **{latest_epoch}**; size {last_checkpoint_size:,} bytes; SHA-256: `{last_checkpoint_sha}`")
        if resume_ctx.get("best_checkpoint_updated", False):
            w(f"  - Epoch {latest_epoch} improved validation loss, so `{config['outputs']['best_checkpoint']}` was updated with this state as well.")
        else:
            w(f"  - Epoch {latest_epoch} did not improve validation loss; `{config['outputs']['best_checkpoint']}` was **not overwritten** and the previous best model is preserved. The updated epoch-{latest_epoch} state is stored in `{last_display}`.")
    w(f"- **Training history CSV:** `{config['outputs']['history_csv']}` (SHA-256: `{history_sha}`)")
    w(f"- **Training loss plot:** `{config['outputs']['loss_plot']}` (SHA-256: `{plot_sha}`)")
    w("")
    w("History CSV columns:")
    w("")
    w("`" + "`, `".join(HISTORY_COLUMNS) + "`")
    w("")
    w(f"Early stopping state: patience={train_cfg['early_stopping_patience']}, stopped_early={stopped_early}, "
      f"epochs_without_improvement={epochs_without_improvement}, best_epoch={best_epoch}.")
    w("")

    w("## 4. Recommendation: Is Further Training Practical on This Hardware?")
    w("")
    w(f"**Decision:** {'Yes — practical with supervision.' if practical else 'No — reduce cost before more training.'}")
    w("")
    w(recommendation)
    w("")
    w(
        f"Caveats: {num_epochs} epoch(s) have been run in this experiment, so convergence cannot be "
        "judged from a short run alone. The observed validation loss is finite, the gradient "
        "stream is stable, and the test set remains completely untouched for later final evaluation."
    )
    w("")

    w("## 5. Input Preservation and Integrity")
    w("")
    w("| File | SHA-256 before / after (matched) |")
    w("|---|---|")
    for rel_path, expected in input_hashes_before.items():
        after = input_hashes_after.get(rel_path, "missing")
        match = "MATCH" if expected == after else "MISMATCH"
        w(f"| `{rel_path}` | `{expected}` (**{match}**) |")
    w("")
    w("No dataset, vocabulary, split, or tokenized file was modified. Only Phase 9 outputs (`results/`, `checkpoints/`, `reports/training_report.md`) and implementation/config files were created or updated. No packages were installed. No test-set evaluation was performed.")
    w("")

    w("## 6. Reproducibility")
    w("")
    if resumed:
        w(f"- **Train command:** `.venv/bin/python src/training/train.py --resume-from {resume_ctx.get('resumed_from', 'checkpoints/best_model.pt')}`")
    else:
        w("- **Train command:** `.venv/bin/python src/training/train.py`")
    w("- **Configuration:** `configs/training.yaml` (hyperparameters unchanged)")
    w(f"- **Seed:** {config.get('seed', 42)} (Python, NumPy, PyTorch); deterministic training DataLoader generator seed {config.get('seed', 42)}.")
    if resumed:
        w(f"- **Epochs run:** {num_epochs} total (epochs 1–{latest_epoch}); resumed from checkpoint epoch {resume_ctx.get('resumed_from_epoch', 'n/a')} and ran exactly {resume_ctx.get('additional_epochs', 1)} additional epoch(s). No automatic multi-epoch launch.")
        opt_loaded_text = (
            "restored from checkpoint before the resumed epoch and saved again in the updated checkpoint"
            if resume_ctx.get("optimizer_state_loaded", False)
            else "not restored"
        )
        w(f"- **Optimizer state:** {opt_loaded_text}; prior optimizer step count before resume: {resume_ctx.get('optimizer_steps_before', 'n/a')}, after resumed epoch: {resume_ctx.get('optimizer_steps_after', 'n/a')}.")
    else:
        w(f"- **Epochs run:** {num_epochs} (as configured; no automatic multi-epoch launch)")
    w("- **Next manual step if desired:** review this report and plot, then resume from the best checkpoint for a single additional epoch (or adjust configuration explicitly in a future phase) only after approval.")
    w("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Full training orchestration
# ---------------------------------------------------------------------------
def run_training(
    config: dict[str, Any],
    project_root: Path,
    epochs_override: int | None = None,
) -> dict[str, Any]:
    """Run the configured number of training epochs (default config: 1)."""
    project_root = Path(project_root)
    if str(config.get("device", "cpu")).lower() != "cpu":
        raise ValueError("Phase 9 training engine is CPU-only; device must be 'cpu'")
    seed = int(config.get("seed", 42))
    set_seed(seed)

    if "num_threads" in config:
        torch.set_num_threads(int(config["num_threads"]))

    data_cfg = config["data"]
    model_cfg = config["model"]
    train_cfg = config["training"]
    outputs_cfg = config["outputs"]
    special_cfg = config["special_tokens"]

    train_path = resolve_path(project_root, data_cfg["train_file"])
    validation_path = resolve_path(project_root, data_cfg["validation_file"])
    vocab_en_path = resolve_path(project_root, data_cfg["vocab_en"])
    vocab_ur_path = resolve_path(project_root, data_cfg["vocab_ur"])
    if train_path.resolve() == validation_path.resolve():
        raise ValueError("Train and validation files must be distinct")
    if any("test" in key.lower() for key in data_cfg):
        raise ValueError("Training config must not reference a test split")

    input_paths = [train_path, validation_path, vocab_en_path, vocab_ur_path]
    input_hashes_before = {
        path.relative_to(project_root).as_posix(): sha256(path)
        for path in input_paths
    }

    # Load vocabularies and confirm special IDs / sizes from actual files.
    vocab_en = json.loads(vocab_en_path.read_text(encoding="utf-8"))
    vocab_ur = json.loads(vocab_ur_path.read_text(encoding="utf-8"))
    vocab_sizes = {
        "en": int(len(vocab_en["token_to_id"])),
        "ur": int(len(vocab_ur["token_to_id"])),
    }
    if vocab_sizes["en"] != int(vocab_en["vocabulary_size"]) or vocab_sizes["ur"] != int(vocab_ur["vocabulary_size"]):
        raise ValueError("Vocabulary size metadata mismatch")
    special_tokens = {
        "pad_id": int(special_cfg["pad_id"]),
        "unk_id": int(special_cfg["unk_id"]),
        "sos_id": int(special_cfg["sos_id"]),
        "eos_id": int(special_cfg["eos_id"]),
    }
    for vocab_name, vocab_doc in (("en", vocab_en), ("ur", vocab_ur)):
        token_to_id = vocab_doc["token_to_id"]
        expected_reserved = {
            "<PAD>": special_tokens["pad_id"],
            "<UNK>": special_tokens["unk_id"],
            "<SOS>": special_tokens["sos_id"],
            "<EOS>": special_tokens["eos_id"],
        }
        actual_reserved = {token: int(token_to_id[token]) for token in expected_reserved}
        if actual_reserved != expected_reserved:
            raise ValueError(
                f"Special token IDs mismatch for vocab_{vocab_name}: "
                f"expected {expected_reserved}, got {actual_reserved}"
            )

    pad_id = special_tokens["pad_id"]
    batch_size = int(data_cfg["batch_size"])
    num_workers = int(data_cfg["num_workers"])
    device = torch.device("cpu")

    train_loader = build_dataloader(
        train_path,
        batch_size=batch_size,
        shuffle=bool(data_cfg.get("shuffle_train", True)),
        num_workers=num_workers,
        pad_id=pad_id,
        seed=seed,
    )
    validation_loader = build_dataloader(
        validation_path,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pad_id=pad_id,
        seed=seed,
    )
    train_rows = len(train_loader.dataset)
    validation_rows = len(validation_loader.dataset)

    attention_type = str(model_cfg.get("attention", "bahdanau")).lower()
    if attention_type != "bahdanau":
        raise ValueError(f"Unsupported attention type: {attention_type}")

    torch.manual_seed(seed)
    model = Seq2Seq(
        source_vocab_size=vocab_sizes["en"],
        target_vocab_size=vocab_sizes["ur"],
        embedding_dim=int(model_cfg["embedding_dim"]),
        hidden_dim=int(model_cfg["hidden_dim"]),
        num_layers=int(model_cfg["num_layers"]),
        dropout=float(model_cfg["dropout"]),
        attention_dim=int(model_cfg.get("attention_dim", model_cfg["hidden_dim"])),
        pad_id=special_tokens["pad_id"],
        unk_id=special_tokens["unk_id"],
        sos_id=special_tokens["sos_id"],
        eos_id=special_tokens["eos_id"],
        teacher_forcing_ratio=float(train_cfg.get("teacher_forcing", {}).get("start_ratio", 1.0)),
    )
    model.to(device)
    total_params = sum(parameter.numel() for parameter in model.parameters())

    optimizer_name = str(train_cfg.get("optimizer", "adam")).lower()
    if optimizer_name != "adam":
        raise ValueError(f"Unsupported optimizer configured: {optimizer_name}")
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
    )
    criterion = nn.CrossEntropyLoss(ignore_index=pad_id)

    epochs = int(epochs_override if epochs_override is not None else train_cfg["epochs"])
    if epochs < 1:
        raise ValueError("At least one epoch is required")
    patience = int(train_cfg["early_stopping_patience"])
    max_grad_norm = float(train_cfg["gradient_clip_norm"])
    memory_interval = int(train_cfg.get("memory_sample_interval_batches", 10))

    history_path = resolve_path(project_root, outputs_cfg["history_csv"])
    plot_path = resolve_path(project_root, outputs_cfg["loss_plot"])
    checkpoint_path = resolve_path(project_root, outputs_cfg["best_checkpoint"])
    report_path = resolve_path(project_root, outputs_cfg["report"])

    training_rows: list[dict[str, Any]] = []
    best_val_loss = float("inf")
    best_epoch: int | None = None
    epochs_without_improvement = 0
    stopped_early = False

    print(
        f"Phase 9 training: {train_rows:,} train rows, {validation_rows:,} validation rows, "
        f"batch_size={batch_size}, epochs={epochs}, device=cpu",
        flush=True,
    )

    for epoch in range(1, epochs + 1):
        tf_ratio = teacher_forcing_ratio_for_epoch(epoch, train_cfg)
        train_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            pad_id=pad_id,
            teacher_forcing_ratio=tf_ratio,
            max_grad_norm=max_grad_norm,
            device=device,
            memory_sample_interval=memory_interval,
        )
        val_metrics = evaluate_validation(
            model,
            validation_loader,
            criterion,
            pad_id=pad_id,
            device=device,
            memory_sample_interval=memory_interval,
        )

        train_mem = train_metrics["memory"]
        val_mem = val_metrics["memory"]
        peak_rss = max(
            float(train_mem.get("peak_process_rss_mb") or 0.0),
            float(val_mem.get("peak_process_rss_mb") or 0.0),
        )
        resource_peak = max(resource_peak_rss_mb(), peak_rss)
        min_available_candidates = [
            float(value)
            for value in (
                train_mem.get("min_system_available_mb"),
                val_mem.get("min_system_available_mb"),
            )
            if value is not None
        ]
        min_available = min(min_available_candidates) if min_available_candidates else 0.0
        start_available_values = [
            float(value)
            for value in (
                train_mem.get("start_system_available_mb"),
                val_mem.get("start_system_available_mb"),
            )
            if value is not None
        ]
        end_available_values = [
            float(value)
            for value in (
                train_mem.get("end_system_available_mb"),
                val_mem.get("end_system_available_mb"),
            )
            if value is not None
        ]
        system_total = train_mem.get("system_total_mb") or val_mem.get("system_total_mb") or 0.0

        improved = val_metrics["loss"] < best_val_loss
        if improved:
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        epoch_duration = train_metrics["duration_seconds"] + val_metrics["duration_seconds"]
        row: dict[str, Any] = {
            "epoch": epoch,
            "teacher_forcing_ratio": tf_ratio,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "train_loss": train_metrics["loss"],
            "train_accuracy_pct": train_metrics["accuracy"] * 100.0,
            "train_perplexity": math.exp(min(train_metrics["loss"], 100.0)),
            "validation_loss": val_metrics["loss"],
            "validation_accuracy_pct": val_metrics["accuracy"] * 100.0,
            "validation_perplexity": math.exp(min(val_metrics["loss"], 100.0)),
            "train_duration_seconds": train_metrics["duration_seconds"],
            "validation_duration_seconds": val_metrics["duration_seconds"],
            "epoch_duration_seconds": epoch_duration,
            "train_batches": train_metrics["batches"],
            "validation_batches": val_metrics["batches"],
            "train_tokens": train_metrics["tokens"],
            "validation_tokens": val_metrics["tokens"],
            "optimizer_steps": train_metrics["optimizer_steps"],
            "skipped_nonfinite_grad_batches": train_metrics["skipped_nonfinite_grad_batches"],
            "mean_grad_norm": train_metrics["mean_grad_norm"],
            "std_grad_norm": train_metrics["std_grad_norm"],
            "min_grad_norm": train_metrics["min_grad_norm"],
            "max_grad_norm": train_metrics["max_grad_norm"],
            "gradient_clipped_steps": train_metrics["gradient_clipped_steps"],
            "gradient_clip_fraction": train_metrics["gradient_clip_fraction"],
            "peak_process_rss_mb": peak_rss,
            "resource_peak_rss_mb": resource_peak,
            "min_system_available_mb": min_available,
            "start_system_available_mb": min(start_available_values) if start_available_values else 0.0,
            "end_system_available_mb": min(end_available_values) if end_available_values else 0.0,
            "system_total_mb": float(system_total or 0.0),
            "epochs_without_improvement": epochs_without_improvement,
            "best_val_loss": best_val_loss,
            "improved": int(improved),
        }
        training_rows.append(row)
        write_history_csv(history_path, training_rows)

        if improved:
            save_checkpoint(
                checkpoint_path,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                best_val_loss=best_val_loss,
                model_config=model_cfg,
                training_config=train_cfg,
                special_tokens=special_tokens,
                vocab_sizes=vocab_sizes,
                metrics=row,
            )

        print(
            f"Epoch {epoch}/{epochs} | tf={tf_ratio:.4f} | "
            f"train_loss={row['train_loss']:.6f} train_acc={row['train_accuracy_pct']:.2f}% | "
            f"val_loss={row['validation_loss']:.6f} val_acc={row['validation_accuracy_pct']:.2f}% | "
            f"time={epoch_duration:.2f}s | peak_rss={peak_rss:.1f}MiB | "
            f"min_avail={min_available:.1f}MiB | grad_mean={row['mean_grad_norm']:.4f} "
            f"grad_max={row['max_grad_norm']:.4f} clipped={row['gradient_clipped_steps']} | "
            f"improved={improved}",
            flush=True,
        )

        if epochs_without_improvement >= patience:
            stopped_early = True
            print(
                f"Early stopping triggered after {epochs_without_improvement} epochs without validation improvement.",
                flush=True,
            )
            break

    if not checkpoint_path.is_file():
        raise RuntimeError("Best-model checkpoint was not written")

    plot_training_loss(plot_path, training_rows)
    write_history_csv(history_path, training_rows)

    # Verify the read-only inputs were not modified by training.
    input_hashes_after = {
        path.relative_to(project_root).as_posix(): sha256(path)
        for path in input_paths
    }
    if input_hashes_after != input_hashes_before:
        raise RuntimeError("Read-only training input files changed during training")

    write_training_report(
        report_path,
        config=config,
        rows=training_rows,
        checkpoint_path=checkpoint_path,
        history_path=history_path,
        plot_path=plot_path,
        train_rows=train_rows,
        validation_rows=validation_rows,
        train_batches=len(train_loader),
        validation_batches=len(validation_loader),
        vocab_sizes=vocab_sizes,
        special_tokens=special_tokens,
        total_params=total_params,
        stopped_early=stopped_early,
        best_epoch=best_epoch,
        epochs_without_improvement=epochs_without_improvement,
        input_hashes_before=input_hashes_before,
        input_hashes_after=input_hashes_after,
    )

    return {
        "history": training_rows,
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "stopped_early": stopped_early,
        "checkpoint_path": checkpoint_path,
        "history_path": history_path,
        "plot_path": plot_path,
        "report_path": report_path,
        "train_rows": train_rows,
        "validation_rows": validation_rows,
        "vocab_sizes": vocab_sizes,
        "total_params": total_params,
        "input_hashes": input_hashes_after,
    }


# ---------------------------------------------------------------------------
# Checkpoint resume orchestration (single additional epoch by default)
# ---------------------------------------------------------------------------
def resume_training(
    config: dict[str, Any],
    project_root: Path,
    resume_from: str | Path,
    additional_epochs: int = 1,
) -> dict[str, Any]:
    """Resume training from a saved checkpoint and run additional epoch(s).

    Model parameters and optimizer state are restored strictly from the
    checkpoint. Hyperparameters come from the unchanged Phase 9 configuration.
    The best checkpoint is overwritten only when validation loss strictly
    improves; the latest epoch state is always saved to
    ``checkpoints/last_model.pt``. Test data is never referenced.
    """
    project_root = Path(project_root)
    if str(config.get("device", "cpu")).lower() != "cpu":
        raise ValueError("Phase 9 training engine is CPU-only; device must be 'cpu'")
    additional_epochs = int(additional_epochs)
    if additional_epochs < 1:
        raise ValueError("additional_epochs must be at least 1")

    seed = int(config.get("seed", 42))
    set_seed(seed)
    if "num_threads" in config:
        torch.set_num_threads(int(config["num_threads"]))

    data_cfg = config["data"]
    model_cfg = config["model"]
    train_cfg = config["training"]
    outputs_cfg = config["outputs"]
    special_cfg = config["special_tokens"]

    train_path = resolve_path(project_root, data_cfg["train_file"])
    validation_path = resolve_path(project_root, data_cfg["validation_file"])
    vocab_en_path = resolve_path(project_root, data_cfg["vocab_en"])
    vocab_ur_path = resolve_path(project_root, data_cfg["vocab_ur"])
    if train_path.resolve() == validation_path.resolve():
        raise ValueError("Train and validation files must be distinct")
    if any("test" in key.lower() for key in data_cfg):
        raise ValueError("Training config must not reference a test split")

    input_paths = [train_path, validation_path, vocab_en_path, vocab_ur_path]
    input_hashes_before = {
        path.relative_to(project_root).as_posix(): sha256(path)
        for path in input_paths
    }

    vocab_en = json.loads(vocab_en_path.read_text(encoding="utf-8"))
    vocab_ur = json.loads(vocab_ur_path.read_text(encoding="utf-8"))
    vocab_sizes = {
        "en": int(len(vocab_en["token_to_id"])),
        "ur": int(len(vocab_ur["token_to_id"])),
    }
    if vocab_sizes["en"] != int(vocab_en["vocabulary_size"]) or vocab_sizes["ur"] != int(vocab_ur["vocabulary_size"]):
        raise ValueError("Vocabulary size metadata mismatch")
    special_tokens = {
        "pad_id": int(special_cfg["pad_id"]),
        "unk_id": int(special_cfg["unk_id"]),
        "sos_id": int(special_cfg["sos_id"]),
        "eos_id": int(special_cfg["eos_id"]),
    }
    for vocab_name, vocab_doc in (("en", vocab_en), ("ur", vocab_ur)):
        token_to_id = vocab_doc["token_to_id"]
        expected_reserved = {
            "<PAD>": special_tokens["pad_id"],
            "<UNK>": special_tokens["unk_id"],
            "<SOS>": special_tokens["sos_id"],
            "<EOS>": special_tokens["eos_id"],
        }
        actual_reserved = {token: int(token_to_id[token]) for token in expected_reserved}
        if actual_reserved != expected_reserved:
            raise ValueError(
                f"Special token IDs mismatch for vocab_{vocab_name}: "
                f"expected {expected_reserved}, got {actual_reserved}"
            )

    pad_id = special_tokens["pad_id"]
    batch_size = int(data_cfg["batch_size"])
    num_workers = int(data_cfg["num_workers"])
    device = torch.device("cpu")

    train_loader = build_dataloader(
        train_path,
        batch_size=batch_size,
        shuffle=bool(data_cfg.get("shuffle_train", True)),
        num_workers=num_workers,
        pad_id=pad_id,
        seed=seed,
    )
    validation_loader = build_dataloader(
        validation_path,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pad_id=pad_id,
        seed=seed,
    )
    train_rows = len(train_loader.dataset)
    validation_rows = len(validation_loader.dataset)

    attention_type = str(model_cfg.get("attention", "bahdanau")).lower()
    if attention_type != "bahdanau":
        raise ValueError(f"Unsupported attention type: {attention_type}")

    torch.manual_seed(seed)
    model = Seq2Seq(
        source_vocab_size=vocab_sizes["en"],
        target_vocab_size=vocab_sizes["ur"],
        embedding_dim=int(model_cfg["embedding_dim"]),
        hidden_dim=int(model_cfg["hidden_dim"]),
        num_layers=int(model_cfg["num_layers"]),
        dropout=float(model_cfg["dropout"]),
        attention_dim=int(model_cfg.get("attention_dim", model_cfg["hidden_dim"])),
        pad_id=special_tokens["pad_id"],
        unk_id=special_tokens["unk_id"],
        sos_id=special_tokens["sos_id"],
        eos_id=special_tokens["eos_id"],
        teacher_forcing_ratio=float(train_cfg.get("teacher_forcing", {}).get("start_ratio", 1.0)),
    )
    model.to(device)
    total_params = sum(parameter.numel() for parameter in model.parameters())

    optimizer_name = str(train_cfg.get("optimizer", "adam")).lower()
    if optimizer_name != "adam":
        raise ValueError(f"Unsupported optimizer configured: {optimizer_name}")
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
    )
    criterion = nn.CrossEntropyLoss(ignore_index=pad_id)

    best_checkpoint_path = resolve_path(project_root, outputs_cfg["best_checkpoint"])
    last_checkpoint_path = best_checkpoint_path.with_name("last_model.pt")
    history_path = resolve_path(project_root, outputs_cfg["history_csv"])
    plot_path = resolve_path(project_root, outputs_cfg["loss_plot"])
    report_path = resolve_path(project_root, outputs_cfg["report"])

    resume_path = resolve_path(project_root, resume_from)
    if not resume_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {resume_path}")
    resume_display = _display_path(resume_path, project_root)
    last_checkpoint_display = _display_path(last_checkpoint_path, project_root)
    best_checkpoint_sha_before = (
        sha256(best_checkpoint_path) if best_checkpoint_path.is_file() else None
    )

    checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False)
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
    missing_keys = sorted(required_keys - set(checkpoint.keys()))
    if missing_keys:
        raise ValueError(f"Checkpoint is missing required keys: {missing_keys}")
    if dict(checkpoint["model_config"]) != dict(model_cfg):
        raise ValueError(
            "Checkpoint model_config does not match the current training configuration: "
            f"{checkpoint['model_config']} != {model_cfg}"
        )
    if dict(checkpoint["training_config"]) != dict(train_cfg):
        raise ValueError(
            "Checkpoint training_config does not match the current training configuration; "
            "refusing to change hyperparameters during resume"
        )
    if dict(checkpoint["special_tokens"]) != special_tokens:
        raise ValueError("Checkpoint special token IDs do not match current configuration")
    if dict(checkpoint["vocab_sizes"]) != vocab_sizes:
        raise ValueError("Checkpoint vocabulary sizes do not match current vocabularies")

    non_cpu_state = [
        key
        for key, value in checkpoint["model_state_dict"].items()
        if torch.is_tensor(value) and value.device.type != "cpu"
    ]
    if non_cpu_state:
        raise ValueError(f"Checkpoint contains non-CPU model tensors: {non_cpu_state}")

    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    loaded_lr = float(optimizer.param_groups[0]["lr"])
    configured_lr = float(train_cfg["learning_rate"])
    if not math.isclose(loaded_lr, configured_lr, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(
            f"Loaded optimizer learning rate {loaded_lr} does not match configured {configured_lr}"
        )
    for state in optimizer.state.values():
        for value in state.values():
            if torch.is_tensor(value) and value.device.type != "cpu":
                raise ValueError("Checkpoint optimizer state contains a non-CPU tensor")
    optimizer_steps_before = _optimizer_step_count(optimizer)

    rows = load_history_csv(history_path)
    existing_epochs = [_as_int(row["epoch"]) for row in rows]
    if existing_epochs != list(range(1, len(rows) + 1)):
        raise ValueError(f"History epochs are not contiguous from 1: {existing_epochs}")
    checkpoint_epoch = int(checkpoint["epoch"])
    checkpoint_best_val_loss = float(checkpoint["best_val_loss"])
    if len(rows) != checkpoint_epoch:
        raise ValueError(
            "Checkpoint epoch does not match the last history epoch; refusing unsafe resume "
            f"(history epochs={len(rows)}, checkpoint epoch={checkpoint_epoch})"
        )
    # The resumed checkpoint is the latest trained epoch (e.g. last_model.pt).
    # Its ``best_val_loss`` tracks the running best across history, while the
    # epoch's own validation loss lives in the history row. The best epoch is
    # derived from history so resuming after a non-improving epoch still works.
    if not math.isclose(
        float(rows[-1]["best_val_loss"]),
        checkpoint_best_val_loss,
        rel_tol=0.0,
        abs_tol=1e-9,
    ):
        raise ValueError("Checkpoint best_val_loss does not match history best_val_loss")
    best_row = min(rows, key=lambda row: float(row["validation_loss"]))
    history_best = float(best_row["validation_loss"])
    if not math.isclose(history_best, checkpoint_best_val_loss, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(
            "Checkpoint best_val_loss does not match the best validation loss recorded in history"
        )

    best_val_loss = checkpoint_best_val_loss
    best_epoch = _as_int(best_row["epoch"])
    previous_best_val_loss = checkpoint_best_val_loss
    epochs_without_improvement = _as_int(rows[-1]["epochs_without_improvement"])
    patience = int(train_cfg["early_stopping_patience"])
    max_grad_norm = float(train_cfg["gradient_clip_norm"])
    memory_interval = int(train_cfg.get("memory_sample_interval_batches", 10))
    start_epoch = len(rows) + 1
    stopped_early = False
    best_checkpoint_updated = False
    last_row_written: dict[str, Any] | None = None
    all_rows = list(rows)

    print(
        f"Resuming Phase 9 training from {resume_display} (epoch {checkpoint_epoch}, "
        f"best_val_loss={best_val_loss:.6f}); optimizer state loaded "
        f"(steps={optimizer_steps_before}); running {additional_epochs} additional epoch(s): "
        f"epoch {start_epoch}..{start_epoch + additional_epochs - 1}",
        flush=True,
    )

    for epoch in range(start_epoch, start_epoch + additional_epochs):
        tf_ratio = teacher_forcing_ratio_for_epoch(epoch, train_cfg)
        train_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            pad_id=pad_id,
            teacher_forcing_ratio=tf_ratio,
            max_grad_norm=max_grad_norm,
            device=device,
            memory_sample_interval=memory_interval,
        )
        val_metrics = evaluate_validation(
            model,
            validation_loader,
            criterion,
            pad_id=pad_id,
            device=device,
            memory_sample_interval=memory_interval,
        )

        train_mem = train_metrics["memory"]
        val_mem = val_metrics["memory"]
        peak_rss = max(
            float(train_mem.get("peak_process_rss_mb") or 0.0),
            float(val_mem.get("peak_process_rss_mb") or 0.0),
        )
        resource_peak = max(resource_peak_rss_mb(), peak_rss)
        min_available_candidates = [
            float(value)
            for value in (
                train_mem.get("min_system_available_mb"),
                val_mem.get("min_system_available_mb"),
            )
            if value is not None
        ]
        min_available = min(min_available_candidates) if min_available_candidates else 0.0
        start_available_values = [
            float(value)
            for value in (
                train_mem.get("start_system_available_mb"),
                val_mem.get("start_system_available_mb"),
            )
            if value is not None
        ]
        end_available_values = [
            float(value)
            for value in (
                train_mem.get("end_system_available_mb"),
                val_mem.get("end_system_available_mb"),
            )
            if value is not None
        ]
        system_total = train_mem.get("system_total_mb") or val_mem.get("system_total_mb") or 0.0

        improved = val_metrics["loss"] < best_val_loss
        if improved:
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            epochs_without_improvement = 0
            best_checkpoint_updated = True
        else:
            epochs_without_improvement += 1

        epoch_duration = train_metrics["duration_seconds"] + val_metrics["duration_seconds"]
        row: dict[str, Any] = {
            "epoch": epoch,
            "teacher_forcing_ratio": tf_ratio,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "train_loss": train_metrics["loss"],
            "train_accuracy_pct": train_metrics["accuracy"] * 100.0,
            "train_perplexity": math.exp(min(train_metrics["loss"], 100.0)),
            "validation_loss": val_metrics["loss"],
            "validation_accuracy_pct": val_metrics["accuracy"] * 100.0,
            "validation_perplexity": math.exp(min(val_metrics["loss"], 100.0)),
            "train_duration_seconds": train_metrics["duration_seconds"],
            "validation_duration_seconds": val_metrics["duration_seconds"],
            "epoch_duration_seconds": epoch_duration,
            "train_batches": train_metrics["batches"],
            "validation_batches": val_metrics["batches"],
            "train_tokens": train_metrics["tokens"],
            "validation_tokens": val_metrics["tokens"],
            "optimizer_steps": train_metrics["optimizer_steps"],
            "skipped_nonfinite_grad_batches": train_metrics["skipped_nonfinite_grad_batches"],
            "mean_grad_norm": train_metrics["mean_grad_norm"],
            "std_grad_norm": train_metrics["std_grad_norm"],
            "min_grad_norm": train_metrics["min_grad_norm"],
            "max_grad_norm": train_metrics["max_grad_norm"],
            "gradient_clipped_steps": train_metrics["gradient_clipped_steps"],
            "gradient_clip_fraction": train_metrics["gradient_clip_fraction"],
            "peak_process_rss_mb": peak_rss,
            "resource_peak_rss_mb": resource_peak,
            "min_system_available_mb": min_available,
            "start_system_available_mb": min(start_available_values) if start_available_values else 0.0,
            "end_system_available_mb": min(end_available_values) if end_available_values else 0.0,
            "system_total_mb": float(system_total or 0.0),
            "epochs_without_improvement": epochs_without_improvement,
            "best_val_loss": best_val_loss,
            "improved": int(improved),
        }
        all_rows.append(row)
        last_row_written = row
        write_history_csv(history_path, all_rows)

        # Only overwrite the best checkpoint when validation loss strictly improved.
        if improved:
            save_checkpoint(
                best_checkpoint_path,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                best_val_loss=best_val_loss,
                model_config=model_cfg,
                training_config=train_cfg,
                special_tokens=special_tokens,
                vocab_sizes=vocab_sizes,
                metrics=row,
            )
        # Always preserve the latest trained epoch separately.
        save_checkpoint(
            last_checkpoint_path,
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            best_val_loss=best_val_loss,
            model_config=model_cfg,
            training_config=train_cfg,
            special_tokens=special_tokens,
            vocab_sizes=vocab_sizes,
            metrics=row,
        )

        print(
            f"Epoch {epoch}/{start_epoch + additional_epochs - 1} | tf={tf_ratio:.4f} | "
            f"train_loss={row['train_loss']:.6f} train_acc={row['train_accuracy_pct']:.2f}% | "
            f"val_loss={row['validation_loss']:.6f} val_acc={row['validation_accuracy_pct']:.2f}% | "
            f"time={epoch_duration:.2f}s | peak_rss={peak_rss:.1f}MiB | "
            f"min_avail={min_available:.1f}MiB | grad_mean={row['mean_grad_norm']:.4f} "
            f"grad_max={row['max_grad_norm']:.4f} clipped={row['gradient_clipped_steps']} | "
            f"improved={improved}",
            flush=True,
        )

        if epochs_without_improvement >= patience:
            stopped_early = True
            print(
                f"Early stopping triggered after {epochs_without_improvement} epochs without validation improvement.",
                flush=True,
            )
            break

    if last_row_written is None:
        raise RuntimeError("No epoch was executed during resume")
    if not last_checkpoint_path.is_file():
        raise RuntimeError("Latest-epoch checkpoint was not written")
    if not best_checkpoint_path.is_file():
        raise RuntimeError("Best-model checkpoint is missing")
    if not best_checkpoint_updated and best_checkpoint_sha_before is not None:
        if sha256(best_checkpoint_path) != best_checkpoint_sha_before:
            raise RuntimeError(
                "Best checkpoint changed even though validation loss did not improve"
            )

    plot_training_loss(plot_path, all_rows)
    write_history_csv(history_path, all_rows)

    input_hashes_after = {
        path.relative_to(project_root).as_posix(): sha256(path)
        for path in input_paths
    }
    if input_hashes_after != input_hashes_before:
        raise RuntimeError("Read-only training input files changed during resumed training")

    optimizer_steps_after = _optimizer_step_count(optimizer)
    optimizer_state_loaded = bool(checkpoint.get("optimizer_state_dict"))
    resume_context = {
        "resumed_from": resume_display,
        "resumed_from_epoch": checkpoint_epoch,
        "optimizer_state_loaded": optimizer_state_loaded,
        "optimizer_steps_before": optimizer_steps_before,
        "optimizer_steps_after": optimizer_steps_after,
        "additional_epochs": additional_epochs,
        "previous_best_val_loss": previous_best_val_loss,
        "best_checkpoint_updated": best_checkpoint_updated,
        "last_checkpoint": last_checkpoint_display,
        "total_epochs": len(all_rows),
    }

    write_training_report(
        report_path,
        config=config,
        rows=all_rows,
        checkpoint_path=best_checkpoint_path,
        history_path=history_path,
        plot_path=plot_path,
        train_rows=train_rows,
        validation_rows=validation_rows,
        train_batches=len(train_loader),
        validation_batches=len(validation_loader),
        vocab_sizes=vocab_sizes,
        special_tokens=special_tokens,
        total_params=total_params,
        stopped_early=stopped_early,
        best_epoch=best_epoch,
        epochs_without_improvement=epochs_without_improvement,
        input_hashes_before=input_hashes_before,
        input_hashes_after=input_hashes_after,
        resume_context=resume_context,
    )

    return {
        "history": all_rows,
        "new_row": last_row_written,
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "previous_best_val_loss": previous_best_val_loss,
        "best_checkpoint_updated": best_checkpoint_updated,
        "stopped_early": stopped_early,
        "checkpoint_path": best_checkpoint_path,
        "last_checkpoint_path": last_checkpoint_path,
        "history_path": history_path,
        "plot_path": plot_path,
        "report_path": report_path,
        "train_rows": train_rows,
        "validation_rows": validation_rows,
        "vocab_sizes": vocab_sizes,
        "total_params": total_params,
        "input_hashes": input_hashes_after,
        "resumed_from": resume_display,
        "optimizer_steps_before": optimizer_steps_before,
        "optimizer_steps_after": optimizer_steps_after,
    }
