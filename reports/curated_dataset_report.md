# Phase 5 — Curated Dataset Generation Report

- **Generated:** 2026-12-28 by `scripts/build_curated_dataset.py`
- **Phase:** 5 — Curated Dataset Generation (reversible prepared partitions; no model training)
- **Authoritative decision source:** `data/processed/manual_review.csv`
- **Inputs read (unchanged):** raw English/Urdu corpus, `data/processed/manual_review.csv`, `data/processed/cleanup_preview.csv`, and `data/processed/human_review_queue.csv`.
- **Outputs created:**
  - `data/processed/candidate_parallel_corpus.csv` — approved and currently safe sentence pairs
  - `data/processed/held_for_manual_review.csv` — 44 unresolved prior `REVIEW` records + 205 human-review queue candidates
  - `data/processed/excluded_records.csv` — 93 approved `REMOVE` records + 353 R1 exact copies + 19 R2 formatting copies
  - `reports/curated_dataset_report.md` — this report
- **Not done:** no raw corpus file modified; `manual_review.csv` not overwritten; no translation repaired; no training dataset split created; no model trained.

## 1. Executive Summary

| Metric | Rows |
|---|---:|
| Original aligned corpus line IDs | 24,525 |
| **Candidate parallel corpus** (`candidate_parallel_corpus.csv`) | **23,811** |
| **Held for manual review** (`held_for_manual_review.csv`) | **249** |
| **Excluded records** (`excluded_records.csv`) | **465** |
| Accounted-for total (disjoint union) | **24,525** |

Partition equation: **23,811 candidate + 249 held + 465 excluded = 24,525 original IDs**. Every ID appears in exactly one partition with its exact original English and Urdu text.

## 2. Partition Accounting

| Partition | Rows | Derivation from `cleanup_preview.csv` |
|---|---:|---|
| `candidate_parallel_corpus.csv` | 23,811 | `KEEP_PREVIEW` |
| `held_for_manual_review.csv` | 249 | `HOLD_PREVIEW` |
| `excluded_records.csv` | 465 | `REMOVE_PREVIEW` |
| **Total** | **24,525** | All original line IDs accounted for once |

## 3. Candidate Parallel Corpus

`candidate_parallel_corpus.csv` contains only approved or currently safe pairs. It includes unflagged non-candidates, finalized reviewed `KEEP` rows, and pending rows that survived R1/R2 and are not in the human-review queue.

| Inclusion basis | Preview action | Rows |
|---|---|---:|
| `UNFLAGGED_NON_CANDIDATE` | `KEEP_UNFLAGGED` | 20,848 |
| `REVIEWED_KEEP` | `KEEP_PREVIOUSLY_REVIEWED_KEEP` | 100 |
| `SAFE_PENDING_SURVIVOR` | `KEEP_PROPOSED_SAFE` | 2,863 |
| **Total candidate corpus** | | **23,811** |

- **Safe pending rows:** 2,863 = 2,518 valid translation variations + 331 R1 exact-pair canonicals + 14 R2 formatting canonicals.
- **Canonical survivors in candidate:** 345 of the 350 combined canonical survivors (331 exact-primary + 14 formatting-primary).
- **Canonical survivors held, not in candidate:** 3993, 7825, 11534, 13276, 14425 (3 semantic-held canonicals + 2 context-held canonicals).
- **No unresolved `REVIEW` rows, no `REMOVE` rows, and no human-review queue records are in the candidate corpus.**

### Reviewed-KEEP exact-pair exception

Exact-pair uniqueness audit: R1/R2 canonical survivors are unique (0 repeated canonical pairs). However, the candidate corpus contains **4 pre-existing exact pairs (8 rows)** whose two members are both finalized `REVIEWED/KEEP` rows in `manual_review.csv`: **692/14366, 2518/19425, 4153/7844, 7597/20465**. Human review explicitly accepted both members of each pair; they are retained because `manual_review.csv` is authoritative and `REVIEWED/KEEP` must be included. They are not R1/R2 canonical survivors and are flagged `reviewed_keep_exact_duplicate=YES` with their peer ID in `reviewed_keep_duplicate_peer_ids`. If strict pair-level uniqueness is required before training, these 8 rows require a separate human decision; they were not silently removed or re-decided here.

## 4. Held for Manual Review

`held_for_manual_review.csv` contains every unresolved record, split into the 44 previously finalized `REVIEW` rows and the 205 unique human-review queue candidates from Phase 3/4. No record is repaired or re-labeled.

| Hold basis | Rows | Meaning |
|---|---:|---|
| `PRIOR_REVIEWED_REVIEW` | 44 | Finalized manual decision `REVIEW`; remains held without change. |
| `HUMAN_REVIEW_QUEUE` | 205 | Unique unresolved Phase 3/4 human-review queue candidates, grouped into five categories. |
| **Total held** | **249** | |

### Human-review queue groups within held file

| Priority | Hold group | Rows |
|---:|---|---:|
| 1 | `CLEAR_DEFECTS` | 3 |
| 2 | `SEMANTIC_MISMATCHES` | 55 |
| 3 | `MIXED_SCRIPT_ISSUES` | 22 |
| 4 | `CONTEXT_DEPENDENT_TRANSLATIONS` | 29 |
| 5 | `REMAINING_DUPLICATE_TRANSLATION_VARIATIONS` | 96 |
| | **Human queue subtotal** | **205** |

- The two Q4/Q5 overlap rows (`9279`, `14616`) remain unique in `CONTEXT_DEPENDENT_TRANSLATIONS` and retain `also_in_duplicate_variation_queue=YES`.
- **Prior `REVIEW` IDs (44):** 380, 1271, 2608, 3012, 4534, 4552, 4674, 4722, 5380, 5502, 5569, 5932, 6164, 7110, 7584, 8055, 8294, 11173, 12465, 12651, 12777, 13053, 13067, 13799, 14096, 14430, 15453, 16140, 16398, 16539, 17276, 17721, 17742, 19450, 19792, 20630, 20991, 21045, 21167, 21725, 21956, 22970, 23025, 24287
- **Held canonical survivors (5):** 3993, 7825, 11534, 13276, 14425 — these stay out of the candidate corpus pending resolution.

## 5. Excluded Records

`excluded_records.csv` contains every approved removal and every redundant duplicate copy. No excluded row is deleted from the original corpus or from the preview files; exclusion is recorded as a partition assignment.

| Exclusion basis | Rule | Rows | Meaning |
|---|---|---:|---|
| `PRIOR_REVIEWED_REMOVE` | `REVIEWED_REMOVE` | 93 | Approved finalized `REMOVE` decision from `manual_review.csv`. |
| `R1_EXACT_DUPLICATE_COPY` | `R1` | 353 | Redundant exact-duplicate copy removed in favor of a lower-ID canonical survivor. |
| `R2_ADDITIONAL_FORMATTING_COPY` | `R2` | 19 | Additional strict punctuation/orthography variant removed after R1. |
| **Total excluded** | | **465** | |

| Excluded primary assessment category | Rows |
|---|---:|
| `EXACT_DUPLICATE_PAIR` | 352 |
| `PREVIOUSLY_REVIEWED_REMOVE` | 93 |
| `MINOR_FORMATTING_PROBLEM` | 17 |
| `POSSIBLE_SEMANTIC_MISMATCH` | 3 |
| **Total** | **465** |

- R1 removes 353 exact copies; R2 adds 19 unique formatting removals after R1; the two sets are disjoint (353 + 19 = 372).
- Two exact-pair R1 canonicals are superseded by lower-ID formatting canonicals under R2: `5445 → 2699` (`FORMAT_002`) and `17836 → 4819` (`FORMAT_005`).
- Preserved canonical targets are recorded in `proposed_canonical_line_id`; no excluded row is also a canonical survivor.

## 6. Validation Results

| # | Required validation | Result | Evidence |
|---:|---|---|---|
| 1 | Every original line ID accounted for | **PASS** | Candidate 23,811 + held 249 + excluded 465 = 24,525; partition ID sets are pairwise disjoint and their union is exactly 1..24,525. |
| 2 | No English–Urdu alignment errors | **PASS** | Every row in all three CSVs matches the raw English and Urdu line at index `original_line_id - 1`; all manual-candidate source text matches raw text. |
| 3 | No repeated canonical exact pairs | **PASS with documented manual-review exception** | Zero repeated exact pairs among R1/R2 canonical survivors (345 in candidate, all unique; 350 total canonical survivors unique). Four pre-existing exact pairs (8 rows: 692/14366, 2518/19425, 4153/7844, 7597/20465) are finalized `REVIEWED/KEEP` pairs retained because `manual_review.csv` is authoritative; they are flagged `reviewed_keep_exact_duplicate=YES` and are not R1/R2 canonicals. See exception note in Section 3. |
| 4 | No unresolved REVIEW records in candidate | **PASS** | All 44 prior `REVIEWED/REVIEW` rows are in `held_for_manual_review.csv`; all 205 human-queue rows are held; candidate contains 0 rows with manual decision `REVIEW` or human-review membership. |
| 5 | No REMOVE records in candidate | **PASS** | All 93 finalized `REVIEWED/REMOVE` rows are in `excluded_records.csv`; candidate contains 0 rows with manual decision `REMOVE`. |
| 6 | No human-review queue records in candidate | **PASS** | All 205 unique queue IDs are in `held_for_manual_review.csv`; `candidate ∩ human_review_queue = 0` IDs. |
| 7 | Preserve original line IDs | **PASS** | No ID was renumbered or dropped; original IDs are retained in all outputs and in `original_line_id`; R1/R2 target canonical IDs are also preserved in `proposed_canonical_line_id`. |
| 8 | Verify raw files using SHA-256 | **PASS** | Both raw corpus SHA-256 hashes match their recorded expected values before and after generation; all 5 source input hashes matched before/after; snapshot of 84 protected existing project files matched exactly. See Section 7. |

## 7. SHA-256 Input Verification

| File | Expected SHA-256 | Actual SHA-256 (before and after) | Status |
|---|---|---|---|
| `data/raw/english-urdu-corpus/english-corpus.txt` | `f26112d13df029aff85c983fd3b3c844fdfa5631ce5ec448b84b654cdb55d439` | `f26112d13df029aff85c983fd3b3c844fdfa5631ce5ec448b84b654cdb55d439` | **MATCH** |
| `data/raw/english-urdu-corpus/urdu-corpus.txt` | `fae76904bb6299fb72316b6bccb2f291daa06cd8a4b4599f4dfcceabeecb2da1` | `fae76904bb6299fb72316b6bccb2f291daa06cd8a4b4599f4dfcceabeecb2da1` | **MATCH** |
| `data/processed/manual_review.csv` | `7022a1b2d9624b70de2e6b4c4ecd3d3aaed7bde9c9920daeff079432e6a2229f` | `7022a1b2d9624b70de2e6b4c4ecd3d3aaed7bde9c9920daeff079432e6a2229f` | **MATCH** |
| `data/processed/cleanup_preview.csv` | `9f6112ff830906716db74a62fcc013b4037bf494cdb7660152527735912d4ddf` | `9f6112ff830906716db74a62fcc013b4037bf494cdb7660152527735912d4ddf` | **MATCH** |
| `data/processed/human_review_queue.csv` | `d20a11fe2cf26816c7eb36aac5d1b51f4d4b660462c4d399601bc2434a9eecff` | `d20a11fe2cf26816c7eb36aac5d1b51f4d4b660462c4d399601bc2434a9eecff` | **MATCH** |

Raw corpus files verified: `english-corpus.txt` and `urdu-corpus.txt` each remain at 24,525 lines with unchanged SHA-256. A before/after snapshot of all 84 other protected project files (excluding the four Phase 5 outputs) also matched exactly; no existing file was modified.

## 8. Output Files

| File | Rows | Columns | SHA-256 | Purpose |
|---|---:|---:|---|---|
| `data/processed/candidate_parallel_corpus.csv` | 23,811 | 20 | `0dfa02b6aefae3b1f354cc07ad2b7a5341c357239f4f641502f7f77ba2f9d135` | Approved and currently safe sentence pairs ready for a later, separately approved split stage. |
| `data/processed/held_for_manual_review.csv` | 249 | 30 | `788fd161de173c3d633118087a22e735371cc467dc087cc62823c45fcac49d86` | Unresolved prior REVIEW rows plus the 205 human-review queue candidates. |
| `data/processed/excluded_records.csv` | 465 | 25 | `1d38ee2fce1d8fed75eddfa5cd0dba09a41ad63a15bbcdd6dc4e895d78e9038e` | Approved REMOVE rows plus R1 exact copies and R2 formatting copies. |
| `reports/curated_dataset_report.md` | — | — | — | This validation report. |

## 9. Reversibility and Next-Stage Constraints

- **Reversible:** every original line ID appears in exactly one output partition with exact original text, and all source files remain byte-for-byte unchanged; the original corpus can be reconstructed from the partition outputs or retained sources.
- **Manual decisions authoritative:** `manual_review.csv` remains unchanged with KEEP 100 / REMOVE 93 / REVIEW 44 and 3,440 PENDING records.
- **No translation repairs:** all English and Urdu strings are exact copies of the raw corpus; no normalization or correction was written.
- **No training yet:** no train/validation/test split was created and no model training, tokenization, vocabulary building, or dataset serialization for training was started.
- **Open exception:** the four reviewed-KEEP exact pairs documented in Section 3 remain in the candidate corpus because overriding them would conflict with the authoritative `KEEP` decisions; resolve them in a later human decision if strict pair-level uniqueness before training is required.

