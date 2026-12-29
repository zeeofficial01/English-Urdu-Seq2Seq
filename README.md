# English-to-Urdu Neural Machine Translation Using Seq2Seq LSTM with Bahdanau Attention

A complete, CPU-only academic neural machine translation (NMT) project that translates English sentences into Urdu with a sequence-to-sequence LSTM encoder-decoder and additive Bahdanau attention. The project covers corpus auditing and curation, tokenization and splitting, from-scratch PyTorch model training, held-out test evaluation, and a local web translator.

**Project status:** Completed academic baseline. The final model is the **Epoch 4** checkpoint, selected by validation loss. On the held-out test set it achieved **BLEU 30.9957** and **chrF 49.2039** across 2,380 sentence pairs. The translator application and its minimal right-to-left Urdu interface are implemented and verified locally.

> **Data and checkpoint availability**
>
> The original dataset does not include verified provenance, license, or citation metadata. To avoid redistributing material with unclear rights, the dataset, derived vocabularies, processed splits, trained checkpoints, and corpus-bearing research artifacts are **not included** in this public release. Only the original code, configurations, safe public documentation, and aggregate evaluation metrics are included; see [`LICENSE`](LICENSE) for the code/documentation license scope. A fresh clone requires approved copies of the model assets described in [Installation](#installation), or a legally obtained dataset prepared as described in [Dataset Information and Redistribution Status](#dataset-information-and-redistribution-status), before training, evaluation, or translation can run.

![English-Urdu Translator Demo](assets/screenshots/translator-demo.png)

---

## Overview

This project builds a word-level English-to-Urdu NMT system from scratch on a CPU-only machine. It uses a single-layer unidirectional LSTM encoder, Bahdanau attention over the encoder states, and an LSTM decoder with greedy autoregressive decoding. The completed pipeline includes:

1. Raw-corpus inspection, alignment auditing, manual-review tracking, deduplication, and train-only vocabulary construction.
2. A grouping-aware 80/10/10 train/validation/test split that prevents the same normalized English source from appearing in more than one split.
3. Model implementation, CPU smoke tests, seven recorded training epochs, and formal final evaluation.
4. A local HTTP service and a minimal browser interface focused entirely on English-to-Urdu translation.

---

## Problem Statement

Machine translation from English to Urdu is challenging for small academic models because Urdu uses a right-to-left Arabic script with different morphology and word order, while available parallel data may be small, noisy, or inconsistently aligned. The project addresses this as a constrained, reproducible baseline:

- Train a neural translator from scratch on a small parallel corpus using only CPU resources.
- Control data leakage and reduce corpus noise before training.
- Measure real translation quality on a held-out test set rather than relying on training loss.
- Expose the trained model through a simple, private, locally hosted translation interface.

---

## Features

- **Word-level Seq2Seq NMT:** LSTM encoder-decoder with additive Bahdanau attention and source-padding masks.
- **CPU-only pipeline:** Training, evaluation, and inference run on CPU with PyTorch.
- **Corpus curation and auditing:** Alignment review, script and empty-side checks, duplicate handling, and documented exclusion decisions.
- **Leakage-resistant splitting:** Normalized English source groups are kept intact within a single split; vocabularies are built from the training split only.
- **Reproducible evaluation:** Teacher-forced diagnostics plus autoregressive corpus BLEU and chrF using SacreBLEU, with detailed error analysis.
- **Local web translator:** A standard-library HTTP server serving a minimal HTML/CSS/JavaScript interface with a centered two-card layout.
- **Translation UX:** English input, RTL Urdu output, loading indicator, copy and clear controls, keyboard shortcut, validation, and user-facing warnings for unknown words or incomplete output.
- **Conservative API behavior:** Input limits, clean JSON errors, no directory traversal, no path leakage, strict security headers, and no external network calls.
- **Reproducible project configuration:** Pinned requirements, YAML model/training configuration, and machine-readable aggregate results.

---

## Model Architecture

The model is a sequence-to-sequence LSTM network with additive Bahdanau attention, implemented from scratch in PyTorch.

| Component | Configuration |
|---|---|
| Source vocabulary | 5,093 IDs (including 4 reserved tokens) |
| Target vocabulary | 4,960 IDs (including 4 reserved tokens) |
| Embedding dimension | 128 for both languages |
| Encoder | Single-layer unidirectional LSTM, input 128, hidden/cell 256 |
| Encoder batching | Packed sequences with dynamic padding; padded encoder outputs are zeroed |
| Attention | Bahdanau additive attention, attention dimension 256, padded positions masked before softmax |
| Decoder | Single-layer LSTM, input 384 (target embedding 128 + context 256), hidden/cell 256 |
| Output projection | Concatenated hidden state 256 + context 256 → linear layer → 4,960 target logits |
| Dropout | 0.1 |
| Total parameters | **5,015,264** (encoder 1,047,168; decoder 3,968,096) |
| Special tokens | `<PAD>` = 0, `<UNK>` = 1, `<SOS>` = 2, `<EOS>` = 3 |
| Decoding | Greedy argmax decoding starting from `<SOS>`, stopping at `<EOS>` or 60 steps |

Observed data lengths: maximum encoded source length 16 tokens; maximum encoded target length 33 tokens including `<SOS>` and `<EOS>`. No raw sequence was truncated. Decoding uses no beam search or repetition penalty.

---

## Dataset Information and Redistribution Status

### Local corpus

The project started from a raw parallel corpus stored locally at `data/raw/english-urdu-corpus/`:

| File | Lines | Bytes | SHA-256 |
|---|---:|---:|---|
| `english-corpus.txt` | 24,525 | 462,321 | `f26112d13df029aff85c983fd3b3c844fdfa5631ce5ec448b84b654cdb55d439` |
| `urdu-corpus.txt` | 24,525 | 930,350 | `fae76904bb6299fb72316b6bccb2f291daa06cd8a4b4599f4dfcceabeecb2da1` |

The raw corpus is small and short-sentence dominated: mean source/reference lengths in the test set are 4.02 and 5.28 tokens. The initial inspection found duplicate sentences, an empty Urdu line, untranslated or wrong-script lines, markup artifacts, and semantic misalignments. These findings motivated a documented curation stage rather than training directly on the raw files.

### Curation and splits

| Stage | Result |
|---|---|
| Raw aligned line pairs | 24,525 |
| Excluded during curation | 465 |
| Held for manual review | 249 |
| Candidate pairs | 23,811 |
| Exact-pair duplicates removed | 4 |
| Final unique pairs | 23,807 |
| Training split | 19,046 pairs |
| Validation split | 2,381 pairs |
| Test split | 2,380 pairs |
| Split method | Grouped by normalized English source, shuffled with seed 42, whole groups assigned 80/10/10 |
| Source leakage across splits | 0 normalized English sentences |
| Training-only vocabulary sizes | English 5,093; Urdu 4,960 |

The test set was not loaded or evaluated during training or model selection. Its 2,380 pairs were used only for the final evaluation.

### Redistribution status

**Dataset provenance and redistribution rights have not been established.** No source name, URL, author, license file, or citation was stored alongside the raw corpus, and no unverified attribution or licensing claim is made here. The corpus also appears to combine heterogeneous text, including Roman Urdu and untranslated English lines, which should be investigated by anyone preparing their own data.

Before publishing or redistributing the raw corpus, processed data, vocabularies, checkpoints, or per-sentence prediction outputs, the following must be documented and verified:

- Original corpus name, creator/maintainer, and source URL.
- License or permission covering redistribution and derived works.
- Required citation or attribution text.
- Whether the trained model and vocabulary files may be released as derivative artifacts.

Until that is resolved, the original dataset, derived assets, and corpus-bearing reports are excluded from this public release and retained only locally. [`reports/curated_dataset_report.md`](reports/curated_dataset_report.md) contains aggregate curation statistics but no corpus sentences; [`reports/README.md`](reports/README.md) explains the public/local-only report split.

### Supplying your own legally obtained dataset

This repository does not provide a dataset. To retrain or re-evaluate the model, obtain your own legally obtained English–Urdu parallel corpus, confirm that its license and provenance permit your intended use, and follow any attribution requirements. Do not assume that the original local corpus can be redistributed.

The included data-preparation scripts document the original research pipeline, but some paths, schemas, and expected hashes are specific to that corpus and will need adaptation for a new dataset. Training, evaluation, and inference expect these local-only files (all excluded by `.gitignore`):

- `data/processed/tokenized_train.jsonl`, `tokenized_validation.jsonl`, and `tokenized_test.jsonl` — one JSON object per pair with at least `original_line_id`, `english_ids`, and `urdu_ids`; Urdu target IDs must begin with `<SOS>` (2) and end with `<EOS>` (3), with no pre-padding.
- `data/processed/vocab_en.json` and `vocab_ur.json` — token-to-ID and ID-to-token mappings with reserved IDs `<PAD>`=0, `<UNK>`=1, `<SOS>`=2, `<EOS>`=3.
- `data/processed/splits/train.csv`, `validation.csv`, and `test.csv` — aligned split files used for evaluation/reporting.
- `checkpoints/best_model.pt` — your own trained checkpoint; required for translation.

For translation-only use, supply your own approved checkpoint and vocabulary files at the expected paths in [Installation](#installation). For retraining, place your prepared tokenized and vocabulary files at the paths referenced by `configs/model.yaml` and `configs/training.yaml`. Keep all corpus-derived files out of Git unless you have confirmed redistribution rights.

---

## Technologies Used

| Category | Tools |
|---|---|
| Language and runtime | Python 3.12 (verified with 3.12.16) |
| Deep learning | PyTorch 2.16.0+cpu — tensors, LSTM, attention, training, inference |
| Data and analysis | NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, matplotlib 3.11.2, tqdm 4.70.2 |
| Evaluation | SacreBLEU 2.6.0 (corpus BLEU and chrF) |
| Configuration | PyYAML 6.0.5 |
| Supporting environment | NLTK 3.10.4 and Jupyter 1.1.1 are pinned in the environment; the translator runtime itself uses PyTorch, PyYAML, and the Python standard library |
| Web interface | HTML5, CSS3, vanilla JavaScript, Python `http.server.ThreadingHTTPServer` |
| Optional development tools | `pytest` and `ruff` listed in `requirements-dev.txt` (not installed in the verified environment) |

The HTTP layer uses no third-party web framework, the frontend uses no build step or external assets, and no pretrained translation model or external API is used.

---

## Training Configuration

Training was performed on CPU only. The configured run length is one epoch per run; the completed experiment consists of seven recorded epochs, with the final run resuming from the Epoch 6 `last_model.pt` checkpoint to complete Epoch 7.

| Setting | Value |
|---|---|
| Train / validation / test pairs | 19,046 / 2,381 / 2,380 |
| Test set usage during training | None |
| Loss | Cross-entropy with `ignore_index=0` for `<PAD>` |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Weight decay | 0.0 |
| Batch size | 16 |
| Gradient clipping | Max norm 1.0 |
| Dropout | 0.1 |
| Random seed | 42 |
| CPU threads | 2 |
| Teacher forcing | Linear schedule from 1.0 to 0.5 over 10 epochs |
| Early stopping | Patience 3 epochs; triggered at Epoch 7 |
| Best epoch | **Epoch 4**, validation loss **1.908117** |
| Validation token accuracy at Epoch 4 | 65.55% |
| Epoch 7 training loss / token accuracy | 0.256629 / 94.63% |
| Epoch 7 validation loss / token accuracy | 2.020090 / 66.40% |
| Training epochs recorded | 7 (one epoch per run; final run resumed from Epoch 6) |
| Total recorded training time | 3,768.56 seconds (62.81 minutes) |
| Peak process RSS during epoch 7 | 555.08 MiB (resource peak RSS 586.02 MiB) |

Epoch 4 was selected strictly by minimum validation loss, not by test performance. Training accuracy continued to rise while validation loss worsened after Epoch 4, indicating overfitting.

---

## Actual Evaluation Results

The best checkpoint (`checkpoints/best_model.pt`, Epoch 4) was evaluated once on the untouched 2,380-pair test set. Autoregressive metrics use greedy decoding and normalized Urdu references.

### Translation quality and teacher-forced diagnostics

| Metric | Result |
|---|---:|
| Test pairs | 2,380 |
| Corpus BLEU | **30.9957** |
| Corpus chrF | **49.2039** |
| Sentence chrF mean / median | 49.63 / 43.79 |
| Mean token F1 | 0.6125 |
| Teacher-forced test loss | 1.886573 |
| Teacher-forced perplexity | 6.5967 |
| Teacher-forced token accuracy | 65.6323% (9,814 / 14,953) |
| Exact-match predictions | 343 (14.41%) |
| Partial predictions | 1,692 (71.09%) |
| Incorrect predictions | 345 (14.50%) |

SacreBLEU 2.6.0 signatures: BLEU `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0`; chrF `nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0`.

### Error and length analysis

| Observation | Result |
|---|---:|
| Predictions emitting `<EOS>` | 2,380 (100%) |
| Empty predictions | 0 |
| Predictions hitting the 60-step cap without `<EOS>` | 0 |
| Predicted `<UNK>` tokens | 0 |
| Source `<UNK>` tokens / sentences | 286 tokens / 264 sentences (2.99% of tokens; 11.09% of sentences) |
| Reference `<UNK>` tokens / sentences | 262 tokens / 239 sentences (2.08% of tokens; 10.04% of sentences) |
| Sentences with adjacent repeated words | 249 (10.46%) |
| Predictions shorter than the reference | 857 (36.01%) |
| Exact match: short references (1–5 tokens) | 268 / 1,387 (19.32%) |
| Exact match: medium references (6–9 tokens) | 75 / 949 (7.90%) |
| Exact match: long references (≥10 tokens) | 0 / 44 (0.00%) |

The model handles short sentences best. Longer sentences, out-of-vocabulary source words, and repeated-word generation remain the main failure modes.

Aggregate artifacts included in the repository:

- [`results/evaluation_metrics.json`](results/evaluation_metrics.json) — full metrics, signatures, diagnostics, and validation evidence.
- [`results/training_history.csv`](results/training_history.csv) — epoch-level loss, accuracy, timing, and gradient statistics.
- [`results/training_loss.png`](results/training_loss.png) — training/validation loss curve.
- [`reports/training_report.md`](reports/training_report.md) — aggregate training report.

The detailed evaluation report and per-sentence prediction files (`results/test_predictions.csv`, `results/translation_examples.txt`) contain original corpus text or examples and are not included in the public release; they are retained locally and excluded by `.gitignore` pending clarification of dataset redistribution rights.

---

## Installation

### 1. Prerequisites

- Linux, macOS, or Windows with Python **3.12** available.
- CPU-only operation is supported; no NVIDIA GPU or CUDA installation is required.
- About 8 GB of RAM was sufficient for the verified training environment; final evaluation used roughly 400 MiB peak RSS.
- Local copies of the withheld model assets described in Step 3 are required to run the translator.

### 2. Create a virtual environment and install dependencies

Run from the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`requirements.txt` pins the direct dependencies and uses the official PyTorch CPU index for `torch==2.16.0+cpu`.

Optional alternatives:

```bash
# Exact transitive environment capture (optional)
python -m pip install -r requirements.lock.txt

# Development tools such as pytest and ruff (optional)
python -m pip install -r requirements-dev.txt
```

Optional environment check:

```bash
.venv/bin/python scripts/verify_environment.py
```

### 3. Supply your own model assets

The repository intentionally does not include dataset or checkpoint files. To launch the translator locally, supply your own approved checkpoint and vocabulary files at the paths expected by `app/inference.py`:

| Asset | Expected path | Purpose |
|---|---|---|
| Epoch 4 best checkpoint | `checkpoints/best_model.pt` | Model weights and saved configuration |
| English vocabulary | `data/processed/vocab_en.json` | Source token-to-ID mapping |
| Urdu vocabulary | `data/processed/vocab_ur.json` | Target ID-to-token mapping |

The checkpoint verified in this project has SHA-256 `0ac812b8e212203e9c8ee78ce836eab5b3c9ceb67fb05d320f0049fd77388dcd`. A public clone cannot run the translator until these assets are supplied from an approved source. See [Supplying your own legally obtained dataset](#supplying-your-own-legally-obtained-dataset) for data rights and preparation requirements.

For retraining or re-evaluation, the split and tokenized files under `data/processed/` are also required and must come from a legally obtained dataset prepared as described above; they are not included in this repository.

---

## How to Run the Translator

From the project root, with the virtual environment created and assets in place:

```bash
.venv/bin/python scripts/run_translation_app.py
```

Open **http://127.0.0.1:8000** in a browser. The command was verified on a temporary isolated port during the readiness audit; the default configuration is `--host 127.0.0.1 --port 8000`.

Optional arguments:

```bash
.venv/bin/python scripts/run_translation_app.py --host 127.0.0.1 --port 8000
```

Health check:

```bash
curl -sS http://127.0.0.1:8000/api/health
```

The application starts a single-process local server, loads the Epoch 4 checkpoint once on CPU, and serves:

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Minimal translator interface |
| `/static/style.css`, `/static/app.js` | GET | Frontend assets |
| `/api/health` | GET | Server and model readiness |
| `/api/info` | GET | Model metadata, epoch, BLEU/chrF, and input limits |
| `/api/translate` | POST | JSON body `{"text": "English sentence"}`; returns Urdu translation and metadata |

The interface submits English text up to **500 characters / 100 tokens**. It displays RTL Urdu, a loading state, copy and clear controls, and warnings when unknown source words are encountered. Out-of-domain sentences may translate poorly because the model is a small baseline. The server is intended for local use only: it has no authentication, TLS, or rate limiting.

### Reproducing training and evaluation

These entry points require locally supplied datasets, vocabularies, and checkpoints prepared as described in [Supplying your own legally obtained dataset](#supplying-your-own-legally-obtained-dataset):

```bash
# Run one fresh epoch using configs/training.yaml (epochs: 1)
.venv/bin/python src/training/train.py

# Resume for one additional epoch from last_model.pt
.venv/bin/python src/training/train.py --resume-from checkpoints/last_model.pt

# Re-run final test evaluation (writes results/ and reports/)
.venv/bin/python scripts/evaluate_test.py
```

Data preparation scripts are in `scripts/`. Public aggregate documentation is under `reports/`; corpus-bearing and working-review reports are local-only and excluded by `.gitignore`.

---

## Project Structure

```text
.
├── app/
│   ├── __init__.py
│   ├── inference.py            # CPU-only translation engine
│   ├── server.py               # Standard-library HTTP server and API
│   └── static/                 # index.html, style.css, app.js
├── checkpoints/                # local-only; checkpoint files gitignored
├── configs/
│   ├── config.yaml             # early project-planning configuration
│   ├── model.yaml              # active model and inference configuration
│   └── training.yaml           # active training configuration
├── data/                       # corpus, splits, vocabularies and tokenized data (gitignored)
│   └── README.md               # data scope, rights status, and local data layout
├── docs/
│   └── architecture.md         # baseline architecture and experimental plan
├── notebooks/                  # placeholder directory
├── outputs/                    # placeholder directories for generated logs/metrics
├── reports/                    # public-safe reports only; corpus-bearing reports stay local-only
├── results/
│   ├── evaluation_metrics.json # aggregate evaluation metrics
│   ├── training_history.csv    # epoch-level training history
│   ├── training_loss.png       # training/validation loss plot
│   ├── test_predictions.csv    # local-only; gitignored, contains corpus text
│   └── translation_examples.txt# local-only; gitignored, contains corpus text
├── scripts/                    # public-safe data preparation, evaluation, and launch scripts
├── src/
│   ├── models/                 # encoder, Bahdanau attention, decoder, Seq2Seq
│   ├── training/               # dataset, dataloader, training engine, CLI entry point
│   └── en_ur_nmt/              # placeholder package namespace
├── tests/
│   └── README.md               # planned test coverage; no automated test suite yet
├── .gitignore
├── LICENSE                     # MIT license for original code/documentation only
├── .vscode/                    # shared editor settings and extension recommendations
├── requirements.txt
├── requirements.lock.txt
├── requirements-dev.txt
└── README.md
```

Additional notes:

- `checkpoints/`, `data/raw/`, `data/interim/`, `data/processed/`, `.venv/`, model weights, Python bytecode, and local outputs are excluded by `.gitignore`.
- Corpus-bearing reports, corpus-bearing review/curation scripts, and per-sentence result artifacts are excluded by the report/script allowlists and explicit result patterns in `.gitignore`; they remain available only locally. See [`reports/README.md`](reports/README.md).
- Historical audit and working-review reports remain local-only and are not part of the public documentation set.

---

## Limitations

- **Dataset rights and availability:** provenance, license, and citation metadata are missing. The dataset, vocabularies, checkpoints, and per-sentence outputs cannot be redistributed until this is resolved.
- **Clean-clone limitation:** the translator depends on gitignored assets; a fresh clone cannot launch inference until approved checkpoint and vocabulary files are supplied.
- **Small, noisy corpus:** only 23,807 curated pairs, mostly short sentences, with a long tail of alignment noise and short-sentence bias. The model is not suitable for production or high-quality open-domain translation.
- **Model quality:** a single-layer unidirectional LSTM with greedy decoding and no subword units or pretrained representations. Source `<UNK>` words affect 11.09% of test sentences; 10.46% of predictions contain adjacent repeated words; no long test sentence was an exact match.
- **Overfitting:** validation loss was lowest at Epoch 4 (1.908117) and rose through Epoch 7 (2.020090), while training accuracy reached 94.63%.
- **Evaluation scope:** one reference per sentence, a single small test split, and no beam search, human evaluation, or statistical significance testing.
- **Local application only:** no authentication, TLS, or rate limiting; 500-character and 100-token input limits; no batch or document translation.
- **Test coverage:** `tests/` contains only a README with planned coverage; no automated `pytest` suite is present. Frontend behavior was verified with a Node VM harness and live HTTP checks, not an automated real-browser test.
- **Historical documentation:** `configs/config.yaml`, `tests/README.md`, and parts of `docs/architecture.md` retain early planning text and do not describe the final pipeline; the active model and training configurations are `configs/model.yaml` and `configs/training.yaml`. `data/README.md` now documents the local-only data policy.
- **License scope:** project code and documentation are MIT-licensed (see [`LICENSE`](LICENSE)); the excluded dataset and derived model artifacts are not covered by that license, and their provenance and redistribution rights remain unverified.

---

## Future Improvements

- **Resolve data provenance and licensing:** identify the corpus source, record license and citation, and publish an approved data card and checksum manifest.
- **Release approved assets separately:** once rights are confirmed, distribute the checkpoint and vocabularies through GitHub Releases or Git LFS rather than committing 60 MB binary files directly. Add a small model card with limitations and metrics.
- **Improve the data pipeline:** expand and diversify the corpus, resolve remaining review items, strengthen alignment checks, and consider transliteration/script normalization.
- **Reduce unknown words:** move from word-level tokenization to subword tokenization (for example, BPE or SentencePiece), especially for morphologically rich Urdu.
- **Strengthen the model:** test deeper LSTM/GRU baselines, pretrained embeddings, and a Transformer baseline; tune dropout, learning rate, and regularization.
- **Improve decoding:** evaluate beam search, length normalization, and repetition penalties, and measure their effect on BLEU, chrF, and repetition errors.
- **Address long sentences:** add targeted training/evaluation for longer inputs and track exact-match performance by length bucket.
- **Add automated testing and CI:** create `pytest` tests for preprocessing, model shapes, evaluation metrics, and API behavior; add JavaScript/browser checks and GitHub Actions.
- **Polish project governance:** add citation metadata, contribution guidelines, and a security policy; update stale planning docs and decide which historical reports belong in the public repository.

---

## License and Data Reuse

The original project code, configuration files, scripts, and documentation in this repository are released under the [MIT License](LICENSE). This license does **not** apply to the third-party English–Urdu dataset, dataset-derived vocabularies or splits, trained checkpoints, prediction outputs, or other third-party materials; those items are not included in this public release and their provenance and redistribution rights have not been verified. See [`LICENSE`](LICENSE) for the full scope statement.
