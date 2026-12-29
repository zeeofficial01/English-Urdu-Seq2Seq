# Data Directory

The original English-to-Urdu dataset is **not included** in this repository.
Its provenance and redistribution license have not been verified, so the raw
corpus, processed datasets, splits, vocabularies, and tokenized files must stay
local and are excluded from the public release by `.gitignore`.

No source or license is claimed for the original dataset here. Do not add it,
derived data, or model files to a public release unless you have independently
confirmed the applicable rights.

| Folder | Purpose | Publish to Git? |
|---|---|---|
| `raw/` | Original corpus files, kept unchanged | No |
| `interim/` | Normalised/tokenised intermediate files | No |
| `processed/` | Model-ready splits, vocabularies, and tokenized JSONL files | No |

The table above describes the local workspace layout only. Only this README and
the empty `.gitkeep` placeholders are intended for publication.

## Supplying your own legally obtained dataset

This repository does not provide a corpus. To retrain or re-evaluate the model:

1. Obtain your own legally obtained English-Urdu parallel corpus.
2. Verify its provenance, license, attribution requirements, and permission for
   your intended use, including any derived artifacts you plan to share.
3. Prepare the files expected by the training and evaluation code:

   - `data/processed/tokenized_train.jsonl`
   - `data/processed/tokenized_validation.jsonl`
   - `data/processed/tokenized_test.jsonl`
   - `data/processed/vocab_en.json`
   - `data/processed/vocab_ur.json`

   The tokenized JSONL records must contain at least `original_line_id`,
   `english_ids`, and `urdu_ids`. Urdu target IDs must start with `<SOS>` (2)
   and end with `<EOS>` (3), with no pre-padding. The vocabulary JSON files use
   reserved IDs `<PAD>`=0, `<UNK>`=1, `<SOS>`=2, and `<EOS>`=3, with matching
   `token_to_id` and `id_to_token` mappings.

4. If you also run the evaluation reporting pipeline, prepare aligned
   `data/processed/splits/train.csv`, `validation.csv`, and `test.csv` files in
   the schema expected by `scripts/evaluate_test.py`.

The included data-preparation scripts document the original research pipeline,
but some paths, schemas, and expected hashes are specific to the original
corpus. Adapt them as needed for your own data. For translation only, you also
need your own checkpoint at `checkpoints/best_model.pt` and vocabulary files at
the paths above.

Keep all corpus-derived files and model weights out of Git unless you have
confirmed that redistribution is permitted.
