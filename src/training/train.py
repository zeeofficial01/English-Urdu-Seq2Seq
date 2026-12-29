#!/usr/bin/env python3
"""Command-line entry point for Phase 9 CPU-only Seq2Seq training.

Default configuration: ``configs/training.yaml``.
The checked-in configuration runs exactly ONE epoch for a fresh experiment.
Use ``--resume-from <checkpoint>`` to resume from a saved checkpoint and run
exactly ONE additional epoch with the existing configuration; the test split is
never referenced.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import yaml  # noqa: E402

from training.engine import resume_training, run_training  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the CPU-only English-to-Urdu Seq2Seq LSTM model."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "training.yaml",
        help="Path to training YAML configuration (default: configs/training.yaml).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Optional explicit epoch override for a fresh run; omitted means use config value (1 by default).",
    )
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help=(
            "Resume from a saved checkpoint and run exactly ONE additional epoch "
            "using the existing config (model + optimizer state restored)."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.resume_from is not None and args.epochs is not None:
        raise SystemExit("--epochs cannot be combined with --resume-from; resume runs exactly one additional epoch")
    config_path = args.config if args.config.is_absolute() else PROJECT_ROOT / args.config
    if not config_path.is_file():
        raise SystemExit(f"Training config not found: {config_path}")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise SystemExit("Training config must be a YAML mapping")
    if str(config.get("device", "cpu")).lower() != "cpu":
        raise SystemExit("Phase 9 supports CPU execution only; set device: cpu")
    if "num_threads" in config:
        import torch

        torch.set_num_threads(int(config["num_threads"]))

    if args.resume_from is not None:
        summary = resume_training(
            config,
            project_root=PROJECT_ROOT,
            resume_from=args.resume_from,
            additional_epochs=1,
        )
        row = summary["new_row"]
    else:
        summary = run_training(
            config,
            project_root=PROJECT_ROOT,
            epochs_override=args.epochs,
        )
        row = summary["history"][-1]

    print("")
    if args.resume_from is not None:
        print("Phase 9 resumed training complete (exactly one additional epoch)")
        print(f"  Resumed from: {summary['resumed_from']}")
        print(
            "  Optimizer state preserved: "
            f"Adam step count {summary['optimizer_steps_before']:,} -> {summary['optimizer_steps_after']:,}"
        )
        print(f"  Previous best validation loss: {summary['previous_best_val_loss']:.6f}")
        print(f"  Best checkpoint updated: {summary['best_checkpoint_updated']}")
        print(f"  Latest checkpoint: {summary['last_checkpoint_path'].relative_to(PROJECT_ROOT)}")
    else:
        print("Phase 9 training experiment complete")
    print(f"  Epochs recorded in history: {len(summary['history'])} (latest epoch {int(row['epoch'])})")
    print(f"  Train rows: {summary['train_rows']:,}; validation rows: {summary['validation_rows']:,}")
    print(f"  Vocab sizes: en={summary['vocab_sizes']['en']:,}, ur={summary['vocab_sizes']['ur']:,}; params={summary['total_params']:,}")
    print(f"  Train loss: {row['train_loss']:.6f}; train token accuracy: {row['train_accuracy_pct']:.2f}%")
    print(f"  Validation loss: {row['validation_loss']:.6f}; validation token accuracy: {row['validation_accuracy_pct']:.2f}%")
    print(f"  Epoch duration: {row['epoch_duration_seconds']:.2f}s")
    print(f"  Peak process RSS: {row['peak_process_rss_mb']:.2f} MiB; min system available: {row['min_system_available_mb']:.2f} MiB")
    print(f"  Best validation loss: {summary['best_val_loss']:.6f} (epoch {summary['best_epoch']})")
    print(f"  Checkpoint: {summary['checkpoint_path'].relative_to(PROJECT_ROOT)}")
    print(f"  History: {summary['history_path'].relative_to(PROJECT_ROOT)}")
    print(f"  Loss plot: {summary['plot_path'].relative_to(PROJECT_ROOT)}")
    print(f"  Report: {summary['report_path'].relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
