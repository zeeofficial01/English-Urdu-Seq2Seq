"""CPU-only inference service for the English-to-Urdu translation interface.

The service loads the Epoch 4 ``best_model.pt`` checkpoint exactly once, reuses
the original ``Seq2Seq`` model and its greedy autoregressive decoder, and runs
all inference under ``model.eval()`` and ``torch.no_grad()``. It never creates
an optimizer, computes gradients, or writes to datasets, vocabularies, or
checkpoints.

Text processing matches the training/evaluation pipeline:
  - English normalization and tokenization are exact copies of the functions in
    ``scripts/normalize_parallel_corpus.py`` and
    ``scripts/prepare_tokenization_and_splits.py`` (those legacy scripts execute
    at import time, so they are kept self-contained here).
  - Urdu display detokenization is the same logic validated on all 2,380 test
    references in Phase 10.
  - Greedy decoding calls the existing ``Seq2Seq.greedy_decode`` method.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import threading
import unicodedata
from pathlib import Path
from typing import Any

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from models import Seq2Seq  # noqa: E402

CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "best_model.pt"
VOCAB_EN_PATH = PROJECT_ROOT / "data" / "processed" / "vocab_en.json"
VOCAB_UR_PATH = PROJECT_ROOT / "data" / "processed" / "vocab_ur.json"
MODEL_CONFIG_PATH = PROJECT_ROOT / "configs" / "model.yaml"
EVALUATION_METRICS_PATH = PROJECT_ROOT / "results" / "evaluation_metrics.json"

EXPECTED_BEST_EPOCH = 4
EXPECTED_SPECIAL_TOKENS = {"pad_id": 0, "unk_id": 1, "sos_id": 2, "eos_id": 3}
RESERVED_TOKEN_STRINGS = frozenset({"<PAD>", "<UNK>", "<SOS>", "<EOS>"})

MAX_INPUT_CHARS = 500
MAX_INPUT_TOKENS = 100
DEFAULT_MAX_DECODE_STEPS = 60
TORCH_NUM_THREADS = 2

# Fallback values from the Phase 10 held-out test evaluation. The live values
# are read from results/evaluation_metrics.json when available.
FALLBACK_PUBLIC_METRICS = {
    "bleu": 30.995719815096624,
    "chrf": 49.20391032857014,
    "test_records": 2380,
}

# ---------------------------------------------------------------------------
# Exact copies of Phase 6 English normalization regexes/functions
# (scripts/normalize_parallel_corpus.py)
# ---------------------------------------------------------------------------
WS_RE = re.compile(r"\s+")
SPACE_AFTER_OPEN_RE = re.compile(r"([\(\[\{])\s+")
EN_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([.,?!:;%\)\]\}])")
EN_SPACE_AFTER_PUNCT_RE = re.compile(r"([,?!;:%])(?=[a-z])")


def collapse_whitespace(text: str) -> str:
    return WS_RE.sub(" ", text).strip()


def normalize_english(text: str) -> str:
    value = unicodedata.normalize("NFC", text)
    value = value.lower()
    value = collapse_whitespace(value)
    value = EN_SPACE_BEFORE_PUNCT_RE.sub(r"\1", value)
    value = SPACE_AFTER_OPEN_RE.sub(r"\1", value)
    value = EN_SPACE_AFTER_PUNCT_RE.sub(r"\1 ", value)
    return collapse_whitespace(value)


# ---------------------------------------------------------------------------
# Exact copies of Phase 7 tokenizer/detokenizer helpers
# (scripts/prepare_tokenization_and_splits.py and scripts/evaluate_test.py)
# ---------------------------------------------------------------------------
EN_APOSTROPHES = {"'", "\u2019"}
WORD_JOINERS = {"\u200c", "\u200d"}  # ZWNJ, ZWJ
OPENING_PUNCT = set("([{«“„‘¿¡")
GLUE_PUNCT = set("/-_=\\\"")


def is_word_char(ch: str) -> bool:
    """Unicode-aware word character: letters, numbers, combining marks, ZWNJ/ZWJ."""
    category = unicodedata.category(ch)
    return category[0] in {"L", "N", "M"} or ch in WORD_JOINERS


def tokenize_english(text: str) -> list[str]:
    """English word-level tokenizer (identical to the Phase 7 tokenizer)."""
    tokens: list[str] = []
    buffer: list[str] = []
    n = len(text)

    def flush() -> None:
        if buffer:
            tokens.append("".join(buffer))
            buffer.clear()

    for index, ch in enumerate(text):
        if is_word_char(ch):
            buffer.append(ch)
        elif ch in EN_APOSTROPHES and buffer and index + 1 < n and is_word_char(text[index + 1]):
            buffer.append(ch)
        elif ch.isspace():
            flush()
        else:
            flush()
            tokens.append(ch)
    flush()
    return tokens


def detokenize_urdu(tokens: list[str]) -> str:
    """Build readable right-to-left Urdu text from word-level tokens.

    Closing punctuation attaches to the previous token; opening punctuation and
    glue characters attach without extra spacing. Reproduces all 2,380 normalized
    Urdu references from the Phase 10 evaluation split exactly.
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
    """SHA-256 over parameter names, shapes, dtypes, and bytes."""
    digest = hashlib.sha256()
    for key in sorted(state_dict):
        tensor = state_dict[key].detach().cpu().contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(str(tensor.dtype).encode("utf-8"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


class InputValidationError(ValueError):
    """User-facing input error that is safe to return from the API."""


def _read_public_metrics(path: Path) -> dict[str, Any]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        return {
            "bleu": float(document["autoregressive_translation"]["corpus_bleu"]["score"]),
            "chrf": float(document["autoregressive_translation"]["corpus_chrf"]["score"]),
            "test_records": int(document["test_data"]["records"]),
        }
    except Exception:
        return dict(FALLBACK_PUBLIC_METRICS)


class TranslationEngine:
    """Loads the best checkpoint once and translates English text to Urdu."""

    def __init__(self) -> None:
        torch.set_num_threads(TORCH_NUM_THREADS)

        model_yaml = yaml.safe_load(MODEL_CONFIG_PATH.read_text(encoding="utf-8"))
        if model_yaml.get("device", "cpu") != "cpu":
            raise RuntimeError("The translation application is CPU-only")
        config_model = dict(model_yaml["model"])
        config_special = {
            "pad_id": int(model_yaml["special_tokens"]["pad_id"]),
            "unk_id": int(model_yaml["special_tokens"]["unk_id"]),
            "sos_id": int(model_yaml["special_tokens"]["sos_id"]),
            "eos_id": int(model_yaml["special_tokens"]["eos_id"]),
        }
        if config_special != EXPECTED_SPECIAL_TOKENS:
            raise RuntimeError("Unexpected special-token configuration")
        self.pad_id = config_special["pad_id"]
        self.unk_id = config_special["unk_id"]
        self.sos_id = config_special["sos_id"]
        self.eos_id = config_special["eos_id"]
        self._reserved_ids = frozenset(config_special.values())

        # Load the Epoch 4 best checkpoint directly on CPU. Optimizer state is
        # never attached to an optimizer and no training state is restored.
        checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
        if int(checkpoint["epoch"]) != EXPECTED_BEST_EPOCH:
            raise RuntimeError(
                f"Expected Epoch {EXPECTED_BEST_EPOCH} best checkpoint, found Epoch {checkpoint['epoch']}"
            )
        if int(checkpoint["metrics"]["epoch"]) != EXPECTED_BEST_EPOCH:
            raise RuntimeError("Checkpoint metrics epoch does not match checkpoint epoch")
        checkpoint_special = {
            "pad_id": int(checkpoint["special_tokens"]["pad_id"]),
            "unk_id": int(checkpoint["special_tokens"]["unk_id"]),
            "sos_id": int(checkpoint["special_tokens"]["sos_id"]),
            "eos_id": int(checkpoint["special_tokens"]["eos_id"]),
        }
        if checkpoint_special != config_special:
            raise RuntimeError("Checkpoint special tokens do not match configuration")
        saved_model_config = dict(checkpoint["model_config"])
        if saved_model_config != config_model:
            raise RuntimeError("Checkpoint model configuration does not match configs/model.yaml")
        if saved_model_config.get("attention") != "bahdanau":
            raise RuntimeError("Unexpected attention mechanism in checkpoint")

        vocab_en_doc = json.loads(VOCAB_EN_PATH.read_text(encoding="utf-8"))
        vocab_ur_doc = json.loads(VOCAB_UR_PATH.read_text(encoding="utf-8"))
        self._validate_vocabulary(vocab_en_doc, "en")
        self._validate_vocabulary(vocab_ur_doc, "ur")
        en_size = int(vocab_en_doc["vocabulary_size"])
        ur_size = int(vocab_ur_doc["vocabulary_size"])
        if checkpoint["vocab_sizes"] != {"en": en_size, "ur": ur_size}:
            raise RuntimeError("Checkpoint vocabulary sizes do not match vocabulary files")

        self._en_token_to_id: dict[str, int] = dict(vocab_en_doc["token_to_id"])
        self._ur_id_to_token: list[str] = list(vocab_ur_doc["id_to_token"])

        model = Seq2Seq(
            source_vocab_size=en_size,
            target_vocab_size=ur_size,
            embedding_dim=int(saved_model_config["embedding_dim"]),
            hidden_dim=int(saved_model_config["hidden_dim"]),
            num_layers=int(saved_model_config["num_layers"]),
            dropout=float(saved_model_config["dropout"]),
            attention_dim=int(saved_model_config["attention_dim"]),
            pad_id=self.pad_id,
            unk_id=self.unk_id,
            sos_id=self.sos_id,
            eos_id=self.eos_id,
            teacher_forcing_ratio=float(
                model_yaml.get("training", {}).get("teacher_forcing_ratio", 0.0)
            ),
        )
        load_result = model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        if load_result.missing_keys or load_result.unexpected_keys:
            raise RuntimeError("Checkpoint state dict did not load cleanly")
        model.to(torch.device("cpu"))
        model.eval()
        self.model = model

        self.max_decode_steps = int(
            model_yaml.get("inference", {}).get("max_decode_steps", DEFAULT_MAX_DECODE_STEPS)
        )
        if self.max_decode_steps <= 0:
            raise RuntimeError("max_decode_steps must be positive")

        public_metrics = _read_public_metrics(EVALUATION_METRICS_PATH)
        self.best_epoch = int(checkpoint["epoch"])
        self._model_info: dict[str, Any] = {
            "architecture": "Seq2Seq LSTM + Bahdanau Attention",
            "best_epoch": self.best_epoch,
            "bleu": round(public_metrics["bleu"], 4),
            "chrf": round(public_metrics["chrf"], 4),
            "inference_device": "CPU",
            "evaluation_note": (
                "BLEU and chrF are previously measured test-set evaluation results "
                f"on {public_metrics['test_records']:,} held-out sentences."
            ),
            "test_records": int(public_metrics["test_records"]),
            "limits": {
                "max_input_chars": MAX_INPUT_CHARS,
                "max_input_tokens": MAX_INPUT_TOKENS,
                "max_decode_steps": self.max_decode_steps,
            },
        }
        self._lock = threading.Lock()

    def _validate_vocabulary(self, document: dict[str, Any], language: str) -> None:
        token_to_id = document["token_to_id"]
        id_to_token = document["id_to_token"]
        size = int(document["vocabulary_size"])
        if size != len(token_to_id) or size != len(id_to_token):
            raise RuntimeError(f"{language} vocabulary size mismatch")
        if any(id_to_token[int(idx)] != token for token, idx in token_to_id.items()):
            raise RuntimeError(f"{language} vocabulary mapping is inconsistent")
        expected = {
            "<PAD>": self.pad_id,
            "<UNK>": self.unk_id,
            "<SOS>": self.sos_id,
            "<EOS>": self.eos_id,
        }
        for token, idx in expected.items():
            if int(token_to_id.get(token, -1)) != idx or id_to_token[idx] != token:
                raise RuntimeError(f"{language} reserved token mapping mismatch")

    def model_info(self) -> dict[str, Any]:
        """Return public model metadata (never internal paths)."""
        return {
            **{key: value for key, value in self._model_info.items() if key != "limits"},
            "limits": dict(self._model_info["limits"]),
        }

    def translate(self, text: str) -> dict[str, Any]:
        """Translate one English sentence using greedy autoregressive decoding."""
        if not isinstance(text, str):
            raise InputValidationError("Please provide the input as text.")

        stripped = text.strip()
        if not stripped:
            raise InputValidationError("Please enter an English sentence to translate.")
        if len(stripped) > MAX_INPUT_CHARS:
            raise InputValidationError(
                f"Input is too long. Please keep it under {MAX_INPUT_CHARS} characters."
            )

        normalized = normalize_english(stripped)
        if not normalized:
            raise InputValidationError("Please enter an English sentence to translate.")
        tokens = tokenize_english(normalized)
        if not tokens:
            raise InputValidationError("Please enter an English sentence to translate.")
        if "".join(ch for ch in normalized if not ch.isspace()) != "".join(tokens):
            raise RuntimeError("Tokenizer coverage check failed")
        if len(tokens) > MAX_INPUT_TOKENS:
            raise InputValidationError(
                f"Input is too long. Please keep it under {MAX_INPUT_TOKENS} tokens."
            )

        unknown_source_tokens = 0
        source_ids_list: list[int] = []
        for token in tokens:
            token_id = self._en_token_to_id.get(token)
            if token_id is None:
                unknown_source_tokens += 1
                token_id = self.unk_id
            source_ids_list.append(int(token_id))

        if self.model.training:
            raise RuntimeError("Translation model must be in eval mode")

        source_ids = torch.tensor([source_ids_list], dtype=torch.long, device="cpu")
        source_lengths = torch.tensor([len(source_ids_list)], dtype=torch.long, device="cpu")
        source_mask = torch.ones((1, len(source_ids_list)), dtype=torch.bool, device="cpu")

        # Reuse the existing greedy decoder. Batch size is one, so generation
        # stops at EOS (or max_steps) for this sentence.
        with self._lock:
            with torch.no_grad():
                generated = self.model.greedy_decode(
                    source_ids,
                    source_lengths,
                    source_mask=source_mask,
                    max_steps=self.max_decode_steps,
                    bos_id=self.sos_id,
                    eos_id=self.eos_id,
                )

        if generated.dim() != 2 or generated.size(0) != 1:
            raise RuntimeError("Unexpected decoder output shape")
        generated_ids = [int(token_id) for token_id in generated[0].tolist()]
        if any(token_id < 0 or token_id >= len(self._ur_id_to_token) for token_id in generated_ids):
            raise RuntimeError("Decoder produced an out-of-range token ID")

        eos_reached = self.eos_id in generated_ids
        if eos_reached:
            stop_index = generated_ids.index(self.eos_id)
            content_ids = generated_ids[:stop_index]
        else:
            content_ids = generated_ids
        max_length_reached = (not eos_reached) and len(generated_ids) >= self.max_decode_steps

        predicted_tokens: list[str] = []
        for token_id in content_ids:
            if token_id in self._reserved_ids:
                continue
            token = self._ur_id_to_token[token_id]
            if not token or token in RESERVED_TOKEN_STRINGS:
                continue
            predicted_tokens.append(token)
        filtered_special_tokens = len(content_ids) - len(predicted_tokens)
        translation = detokenize_urdu(predicted_tokens)

        warnings: list[str] = []
        if unknown_source_tokens:
            noun = "word was" if unknown_source_tokens == 1 else "words were"
            warnings.append(
                f"{unknown_source_tokens} input {noun} outside the model's vocabulary and treated as unknown."
            )
        if filtered_special_tokens:
            warnings.append("Reserved control tokens were removed from the displayed translation.")
        if max_length_reached:
            warnings.append(
                "The translation reached the maximum output length and may be incomplete."
            )
        if not translation:
            warnings.append("The model did not produce a displayable translation for this input.")

        return {
            "translation": translation,
            "source_language": "en",
            "target_language": "ur",
            "target_direction": "rtl",
            "input_tokens": len(tokens),
            "unknown_source_tokens": unknown_source_tokens,
            "output_tokens": len(predicted_tokens),
            "eos_reached": eos_reached,
            "max_length_reached": max_length_reached,
            "warnings": warnings,
        }
