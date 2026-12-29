#!/usr/bin/env python3
"""Independent Phase 10 verification (read-only; writes nothing)."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

import sacrebleu
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_HASHES = {
    "checkpoints/best_model.pt": "0ac812b8e212203e9c8ee78ce836eab5b3c9ceb67fb05d320f0049fd77388dcd",
    "checkpoints/last_model.pt": "329ff6744bce0460d8fef2f1e03de223f05e36f1e6b05182c52af057c2fb7f99",
    "data/processed/splits/test.csv": "30ffd8202cb4608df106b4eebc215c9aa8967cbca088c82ca155bf2b0a7ba922",
    "data/processed/tokenized_test.jsonl": "60cfade070d8bc92dd915a76c2969086b613cb2cd04fb89526215acb01c7d780",
    "data/processed/vocab_en.json": "faaa794511c6c09425403b4a7203a3af43ae91ac3de8f50eb4d4c7a9367aef9f",
    "data/processed/vocab_ur.json": "a72ee9ad719ed2288bc5d5ec25ae3997edc9f5572900d195caa958caf78e7ffe",
    "results/training_history.csv": "42ced9ae42235f390c11fd9e13ec7e278d3103a5789d17543c4d85e460e6f9cb",
    "configs/model.yaml": "41d0a14d83cf2d2ba2b29d7a807e75c8c98f38ecfde9c410b4979dc0a2486398",
    "configs/training.yaml": "375afdaee1e401ac78f21d60a14dc9217c8cda80879a740fb5450c9e4abb3cdc",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def state_dict_checksum(state_dict: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for key in sorted(state_dict):
        tensor = state_dict[key].detach().cpu().contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(str(tensor.dtype).encode("utf-8"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def check(name: str, condition: bool, detail: str) -> bool:
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}: {detail}")
    return condition


def main() -> None:
    results: list[bool] = []
    metrics = json.loads((PROJECT_ROOT / "results/evaluation_metrics.json").read_text(encoding="utf-8"))
    with (PROJECT_ROOT / "results/test_predictions.csv").open(encoding="utf-8", newline="") as handle:
        pred_rows = list(csv.DictReader(handle))
    with (PROJECT_ROOT / "data/processed/splits/test.csv").open(encoding="utf-8", newline="") as handle:
        test_rows = list(csv.DictReader(handle))
    history = list(csv.DictReader((PROJECT_ROOT / "results/training_history.csv").open(encoding="utf-8", newline="")))

    # 1. Epoch 4 best checkpoint loaded
    checkpoint = torch.load(PROJECT_ROOT / "checkpoints/best_model.pt", map_location="cpu", weights_only=False)
    sd_checksum = state_dict_checksum(checkpoint["model_state_dict"])
    best_hist = min(history, key=lambda r: float(r["validation_loss"]))
    results.append(
        check(
            "1. Epoch 4 best checkpoint",
            int(checkpoint["epoch"]) == 4
            and int(checkpoint["metrics"]["epoch"]) == 4
            and abs(float(checkpoint["best_val_loss"]) - 1.9081165060416874) < 1e-12
            and int(best_hist["epoch"]) == 4
            and abs(float(best_hist["validation_loss"]) - 1.9081165060416874) < 1e-12
            and metrics["checkpoint"]["epoch"] == 4
            and metrics["checkpoint"]["sha256"] == EXPECTED_HASHES["checkpoints/best_model.pt"]
            and metrics["validation"]["model_state_dict_checksum_before"] == sd_checksum
            and metrics["validation"]["model_state_dict_checksum_after"] == sd_checksum,
            "checkpoint epoch=4, best_val_loss=1.9081165060416874, matches history best and state checksum "
            f"{sd_checksum[:16]}...",
        )
    )

    # 2. Exactly 2,380 test records evaluated
    csv_ids = [int(r["original_line_id"]) for r in pred_rows]
    test_ids = [int(r["original_line_id"]) for r in test_rows]
    indices_ok = [int(r["test_index"]) for r in pred_rows] == list(range(2380))
    results.append(
        check(
            "2. Exactly 2,380 test records",
            len(pred_rows) == 2380
            and len(test_rows) == 2380
            and csv_ids == test_ids
            and indices_ok
            and metrics["test_data"]["records"] == 2380
            and metrics["validation"]["test_records_evaluated"] == 2380
            and metrics["teacher_forced_diagnostic"]["valid_target_tokens"] == 14953,
            f"CSV rows={len(pred_rows)}, ids/order match test.csv, valid target tokens=14,953 (incl. EOS, excl. PAD)",
        )
    )

    # 3. No training or optimizer updates
    results.append(
        check(
            "3. No training/optimizer updates",
            metrics["validation"]["train_or_optimizer_updates"] is False
            and metrics["validation"]["model_weights_unchanged"] is True
            and metrics["validation"]["gradients_created"] is False
            and metrics["validation"]["torch_no_grad_used"] is True
            and metrics["validation"]["model_eval_mode"] is True
            and metrics["validation"]["model_state_dict_checksum_before"]
            == metrics["validation"]["model_state_dict_checksum_after"],
            "model.eval(), torch.no_grad(), zero gradients, model state checksum unchanged before/after",
        )
    )

    # 4. Test data was not used for model selection
    training_yaml_text = (PROJECT_ROOT / "configs/training.yaml").read_text(encoding="utf-8")
    results.append(
        check(
            "4. Test data not used for model selection",
            metrics["validation"]["test_used_for_model_selection"] is False
            and int(best_hist["epoch"]) == 4
            and "tokenized_test" not in training_yaml_text
            and "test.csv" not in training_yaml_text,
            "best epoch=4 selected by validation loss; training config has no test path",
        )
    )

    # 5. Original test dataset unchanged
    test_hashes_ok = all(
        sha256(PROJECT_ROOT / rel) == expected
        for rel, expected in EXPECTED_HASHES.items()
        if rel.startswith("data/processed/splits/test") or rel == "data/processed/tokenized_test.jsonl"
    )
    results.append(
        check(
            "5. Original test dataset unchanged",
            test_hashes_ok
            and metrics["validation"]["data_and_checkpoint_hashes_unchanged"] is True
            and metrics["validation"]["input_hashes_before"] == metrics["validation"]["input_hashes_after"],
            "test.csv and tokenized_test.jsonl SHA-256 match pre-evaluation baselines",
        )
    )

    # 6. Vocabularies unchanged
    vocab_hashes_ok = all(
        sha256(PROJECT_ROOT / rel) == expected
        for rel, expected in EXPECTED_HASHES.items()
        if rel.startswith("data/processed/vocab_")
    )
    results.append(
        check(
            "6. Vocabularies unchanged",
            vocab_hashes_ok,
            "vocab_en.json and vocab_ur.json SHA-256 match baselines; sizes 5,093 / 4,960",
        )
    )

    # 7. CPU-only execution
    all_checkpoint_tensors_cpu = all(
        (not torch.is_tensor(v)) or v.device.type == "cpu"
        for v in checkpoint["model_state_dict"].values()
    )
    results.append(
        check(
            "7. CPU-only execution",
            torch.cuda.is_available() is False
            and metrics["environment"]["device"] == "cpu"
            and metrics["environment"]["cpu_only_execution"] is True
            and metrics["environment"]["torch_cuda_available"] is False
            and "+cpu" in metrics["environment"]["torch"]
            and all_checkpoint_tensors_cpu,
            f"torch={metrics['environment']['torch']}, cuda_available=False, all checkpoint model tensors CPU",
        )
    )

    # 8. BLEU and chrF reproducible from saved predictions CSV
    hyps = [r["predicted_urdu"] for r in pred_rows]
    refs = [r["reference_urdu_normalized"] for r in pred_rows]
    bleu_metric = sacrebleu.metrics.BLEU()
    chrf_metric = sacrebleu.metrics.CHRF()
    bleu_score = bleu_metric.corpus_score(hyps, [refs])
    chrf_score = chrf_metric.corpus_score(hyps, [refs])
    bleu_repeat = sacrebleu.metrics.BLEU().corpus_score(hyps, [refs]).score
    chrf_repeat = sacrebleu.metrics.CHRF().corpus_score(hyps, [refs]).score
    bleu_ok = (
        bleu_score.score == bleu_repeat == metrics["autoregressive_translation"]["corpus_bleu"]["score"]
        and str(bleu_metric.get_signature()) == metrics["autoregressive_translation"]["corpus_bleu"]["signature"]
    )
    chrf_ok = (
        chrf_score.score == chrf_repeat == metrics["autoregressive_translation"]["corpus_chrf"]["score"]
        and str(chrf_metric.get_signature()) == metrics["autoregressive_translation"]["corpus_chrf"]["signature"]
    )
    results.append(
        check(
            "8. BLEU and chrF reproducible",
            bleu_ok and chrf_ok,
            f"BLEU={bleu_score.score:.6f}, chrF={chrf_score.score:.6f}, identical on fresh recomputation",
        )
    )

    # 9. Special tokens excluded from displayed translations
    special_strings = ["<PAD>", "<UNK>", "<SOS>", "<EOS>"]
    leaks = [r["original_line_id"] for r in pred_rows if any(s in r["predicted_urdu"] for s in special_strings)]
    examples_text = (PROJECT_ROOT / "results/translation_examples.txt").read_text(encoding="utf-8")
    prediction_lines = [line for line in examples_text.splitlines() if line.startswith("Model prediction:")]
    examples_leaks = [line for line in prediction_lines if any(s in line for s in special_strings)]
    example_count = len(re.findall(r"^Example \d+", examples_text, flags=re.MULTILINE))
    examples_ok = (
        not leaks
        and not examples_leaks
        and example_count >= 30
        and all(f"# {bucket}" in examples_text for bucket in ("Short sentences", "Medium sentences", "Long sentences"))
    )
    results.append(
        check(
            "9. Special tokens excluded from displayed translations",
            examples_ok,
            f"0 leaks in {len(pred_rows)} CSV predictions and {len(prediction_lines)} displayed example predictions; "
            f"{example_count} examples include short/medium/long sections",
        )
    )

    # 10. No checkpoint modified
    checkpoint_hashes_ok = all(
        sha256(PROJECT_ROOT / rel) == expected
        for rel, expected in EXPECTED_HASHES.items()
        if rel.startswith("checkpoints/")
    )
    results.append(
        check(
            "10. No checkpoint modified",
            checkpoint_hashes_ok
            and metrics["checkpoint"]["file_unchanged"] is True
            and metrics["validation"]["data_and_checkpoint_hashes_unchanged"] is True,
            "best_model.pt and last_model.pt SHA-256 match baselines before/after evaluation",
        )
    )

    print("")
    print(f"OVERALL: {sum(results)}/{len(results)} checks passed")
    if not all(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
