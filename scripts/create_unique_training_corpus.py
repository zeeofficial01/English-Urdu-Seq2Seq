#!/usr/bin/env python3
"""Phase 6: create the final unique training corpus from the curated candidate corpus.

Source:
  - data/processed/candidate_parallel_corpus.csv

Read-only verification inputs:
  - data/raw/english-urdu-corpus/english-corpus.txt
  - data/raw/english-urdu-corpus/urdu-corpus.txt
  - data/processed/manual_review.csv
  - data/processed/cleanup_preview.csv
  - data/processed/human_review_queue.csv

New outputs created by this script:
  - data/processed/training_corpus_unique.csv
  - reports/training_corpus_unique_report.md

Operation:
  Group candidate rows by exact (english, urdu) equality. Retain the lowest
  original_line_id as the single canonical row for each exact pair, and record
  every contributing candidate line ID in source_line_ids (semicolon-delimited,
  ascending). duplicate_count is the number of duplicate copies removed for the
  group (group size minus one; 0 for a unique pair).

No normalization, tokenization, splitting, translation repair, source-file
modification, or model training is performed.
"""

from __future__ import annotations

import csv
import hashlib
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "english-urdu-corpus"
REPORTS_DIR = PROJECT_ROOT / "reports"

RAW_EN_PATH = RAW_DIR / "english-corpus.txt"
RAW_UR_PATH = RAW_DIR / "urdu-corpus.txt"
MANUAL_REVIEW_CSV = DATA_PROCESSED / "manual_review.csv"
CANDIDATE_CSV = DATA_PROCESSED / "candidate_parallel_corpus.csv"
CLEANUP_PREVIEW_CSV = DATA_PROCESSED / "cleanup_preview.csv"
HUMAN_REVIEW_QUEUE_CSV = DATA_PROCESSED / "human_review_queue.csv"

OUTPUT_TRAINING_CSV = DATA_PROCESSED / "training_corpus_unique.csv"
OUTPUT_REPORT = REPORTS_DIR / "training_corpus_unique_report.md"

EXPECTED_INPUT_HASHES = {
    "data/raw/english-urdu-corpus/english-corpus.txt": "f26112d13df029aff85c983fd3b3c844fdfa5631ce5ec448b84b654cdb55d439",
    "data/raw/english-urdu-corpus/urdu-corpus.txt": "fae76904bb6299fb72316b6bccb2f291daa06cd8a4b4599f4dfcceabeecb2da1",
    "data/processed/manual_review.csv": "7022a1b2d9624b70de2e6b4c4ecd3d3aaed7bde9c9920daeff079432e6a2229f",
    "data/processed/candidate_parallel_corpus.csv": "0dfa02b6aefae3b1f354cc07ad2b7a5341c357239f4f641502f7f77ba2f9d135",
    "data/processed/cleanup_preview.csv": "9f6112ff830906716db74a62fcc013b4037bf494cdb7660152527735912d4ddf",
    "data/processed/human_review_queue.csv": "d20a11fe2cf26816c7eb36aac5d1b51f4d4b660462c4d399601bc2434a9eecff",
}

EXPECTED_RAW_COUNT = 24525
EXPECTED_CANDIDATE_ROWS = 23811
EXPECTED_UNIQUE_ROWS = 23807
EXPECTED_DUPLICATE_GROUPS = [
    [692, 14366],
    [2518, 19425],
    [4153, 7844],
    [7597, 20465],
]

MANUAL_COLUMNS = [
    "original_line_id", "english", "urdu", "issue_categories", "severity",
    "review_status", "decision", "reviewer_notes",
]

CANDIDATE_COLUMNS = [
    "original_line_id", "english", "urdu", "inclusion_status",
    "inclusion_basis", "preview_action", "source_group",
    "manual_review_status", "manual_decision", "reviewer_notes",
    "issue_categories", "severity", "primary_assessment_category",
    "canonical_survivor", "proposed_canonical_line_id", "exact_pair_group_id",
    "formatting_group_id", "reviewed_keep_exact_duplicate",
    "reviewed_keep_duplicate_peer_ids", "rationale",
]

PREVIEW_COLUMNS = [
    "original_line_id", "english", "urdu", "source_group",
    "manual_review_status", "existing_decision", "existing_reviewer_notes",
    "issue_categories", "severity", "primary_assessment_category",
    "proposed_action", "proposed_final_dataset_status", "mechanical_rule",
    "r1_proposed_removal", "r2_additional_proposed_removal",
    "canonical_survivor", "proposed_canonical_line_id", "exact_pair_group_id",
    "exact_pair_role", "formatting_group_id", "formatting_group_type",
    "formatting_role_after_r1", "human_review_required", "human_review_group",
    "human_review_queues_source", "rationale",
]

QUEUE_COLUMNS = [
    "queue_item_id", "queue_order", "review_group", "review_group_priority",
    "review_focus", "original_line_id", "english", "urdu", "review_status",
    "decision", "reviewer_notes", "issue_categories", "severity",
    "assessment_primary_category", "suggested_disposition",
    "human_review_queues_source", "also_in_duplicate_variation_queue",
    "context_risk_level", "context_reviewed_ids", "context_reviewed_decisions",
    "context_review_note", "human_review_rationale",
]

TRAINING_COLUMNS = [
    "original_line_id", "english", "urdu", "source_line_ids", "duplicate_count",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path):
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    return fieldnames, rows


def snapshot_protected_files() -> dict[str, str]:
    excluded = {
        OUTPUT_TRAINING_CSV.relative_to(PROJECT_ROOT).as_posix(),
        OUTPUT_REPORT.relative_to(PROJECT_ROOT).as_posix(),
    }
    skip_dirs = {".venv", "outputs", "__pycache__", ".git"}
    protected: dict[str, str] = {}
    for path in PROJECT_ROOT.rglob("*"):
        rel = path.relative_to(PROJECT_ROOT)
        if not path.is_file() or rel.as_posix() in excluded:
            continue
        if any(part in skip_dirs for part in rel.parts):
            continue
        protected[rel.as_posix()] = sha256(path)
    return protected


def parse_source_id_string(value: str) -> list[int]:
    if not value:
        raise SystemExit("Empty source_line_ids value")
    parts = value.split(";")
    if any(not part.isdigit() for part in parts):
        raise SystemExit(f"Invalid source_line_ids value: {value!r}")
    ids = [int(part) for part in parts]
    if ids != sorted(ids) or len(ids) != len(set(ids)):
        raise SystemExit(f"source_line_ids not ascending/unique: {value!r}")
    return ids


# ---------------------------------------------------------------------------
# Pre-run snapshot and immutable-input verification
# ---------------------------------------------------------------------------
PRE_SNAPSHOT = snapshot_protected_files()
for rel_path, expected_hash in EXPECTED_INPUT_HASHES.items():
    actual_hash = sha256(PROJECT_ROOT / rel_path)
    if actual_hash != expected_hash:
        raise SystemExit(
            f"Input integrity failure: {rel_path}: {actual_hash} != {expected_hash}"
        )

raw_english = RAW_EN_PATH.read_text(encoding="utf-8").splitlines()
raw_urdu = RAW_UR_PATH.read_text(encoding="utf-8").splitlines()
if len(raw_english) != EXPECTED_RAW_COUNT or len(raw_urdu) != EXPECTED_RAW_COUNT:
    raise SystemExit("Raw corpora must each contain 24,525 lines")

manual_fieldnames, manual_rows = read_csv(MANUAL_REVIEW_CSV)
if manual_fieldnames != MANUAL_COLUMNS:
    raise SystemExit(f"Unexpected manual_review.csv columns: {manual_fieldnames}")
manual_by_id = {int(row["original_line_id"]): row for row in manual_rows}
if len(manual_rows) != 3677 or len(manual_by_id) != 3677:
    raise SystemExit("manual_review.csv must contain 3,677 unique rows")
manual_reviewed_counts = Counter(
    row["decision"] for row in manual_rows if row["review_status"] == "REVIEWED"
)
if manual_reviewed_counts != {"KEEP": 100, "REMOVE": 93, "REVIEW": 44}:
    raise SystemExit(f"Unexpected reviewed decision counts: {manual_reviewed_counts}")
if sum(row["review_status"] == "PENDING" for row in manual_rows) != 3440:
    raise SystemExit("Expected 3,440 PENDING manual rows")
for line_id, row in manual_by_id.items():
    if row["english"] != raw_english[line_id - 1] or row["urdu"] != raw_urdu[line_id - 1]:
        raise SystemExit(f"Manual row {line_id} text differs from raw corpus")

preview_fieldnames, preview_rows = read_csv(CLEANUP_PREVIEW_CSV)
if preview_fieldnames != PREVIEW_COLUMNS or len(preview_rows) != EXPECTED_RAW_COUNT:
    raise SystemExit("cleanup_preview.csv schema/count validation failed")
preview_by_id = {int(row["original_line_id"]): row for row in preview_rows}
if len(preview_by_id) != EXPECTED_RAW_COUNT:
    raise SystemExit("cleanup_preview.csv has duplicate IDs")
for line_id, row in preview_by_id.items():
    if row["english"] != raw_english[line_id - 1] or row["urdu"] != raw_urdu[line_id - 1]:
        raise SystemExit(f"Preview text differs from raw at line {line_id}")

queue_fieldnames, queue_rows = read_csv(HUMAN_REVIEW_QUEUE_CSV)
if queue_fieldnames != QUEUE_COLUMNS or len(queue_rows) != 205:
    raise SystemExit("human_review_queue.csv schema/count validation failed")
human_queue_ids = {int(row["original_line_id"]) for row in queue_rows}
if len(human_queue_ids) != 205:
    raise SystemExit("human_review_queue.csv has duplicate IDs")
for row in queue_rows:
    line_id = int(row["original_line_id"])
    if row["english"] != raw_english[line_id - 1] or row["urdu"] != raw_urdu[line_id - 1]:
        raise SystemExit(f"Queue text differs from raw at line {line_id}")

# ---------------------------------------------------------------------------
# Load and validate the curated candidate corpus
# ---------------------------------------------------------------------------
candidate_fieldnames, candidate_rows = read_csv(CANDIDATE_CSV)
if candidate_fieldnames != CANDIDATE_COLUMNS:
    raise SystemExit("Unexpected candidate_parallel_corpus.csv columns")
if len(candidate_rows) != EXPECTED_CANDIDATE_ROWS:
    raise SystemExit("candidate_parallel_corpus.csv must contain 23,811 rows")

candidate_by_id: dict[int, dict] = {}
for position, row in enumerate(candidate_rows, 1):
    line_id = int(row["original_line_id"])
    if line_id in candidate_by_id:
        raise SystemExit(f"Duplicate candidate line ID: {line_id}")
    candidate_by_id[line_id] = row
    if row["english"] != raw_english[line_id - 1] or row["urdu"] != raw_urdu[line_id - 1]:
        raise SystemExit(f"Candidate row {line_id} text differs from raw corpus")
    preview_row = preview_by_id[line_id]
    if (
        preview_row["proposed_final_dataset_status"] != "KEEP_PREVIEW"
        or row["preview_action"] != preview_row["proposed_action"]
        or row["english"] != preview_row["english"]
        or row["urdu"] != preview_row["urdu"]
    ):
        raise SystemExit(f"Candidate row {line_id} conflicts with cleanup preview")
    manual_row = manual_by_id.get(line_id)
    if manual_row is None:
        if (
            row["manual_review_status"] != "NOT_CANDIDATE"
            or row["manual_decision"] != ""
            or row["reviewer_notes"] != ""
            or row["preview_action"] != "KEEP_UNFLAGGED"
        ):
            raise SystemExit(f"Non-candidate fields altered at line {line_id}")
    else:
        for candidate_field, manual_field in (
            ("manual_review_status", "review_status"),
            ("manual_decision", "decision"),
            ("reviewer_notes", "reviewer_notes"),
            ("issue_categories", "issue_categories"),
            ("severity", "severity"),
        ):
            if row[candidate_field] != manual_row[manual_field]:
                raise SystemExit(
                    f"Candidate row {line_id} does not preserve {manual_field}"
                )
        if manual_row["review_status"] == "REVIEWED":
            if manual_row["decision"] != "KEEP" or row["preview_action"] != "KEEP_PREVIOUSLY_REVIEWED_KEEP":
                raise SystemExit(f"Non-KEEP reviewed row in candidate: {line_id}")
        elif manual_row["review_status"] == "PENDING":
            if row["preview_action"] != "KEEP_PROPOSED_SAFE":
                raise SystemExit(f"Pending candidate row unexpected action: {line_id}")
        else:
            raise SystemExit(f"Unexpected manual status at line {line_id}")

candidate_ids = set(candidate_by_id)
candidate_rows_in_order = [int(row["original_line_id"]) for row in candidate_rows]
if candidate_rows_in_order != sorted(candidate_rows_in_order):
    raise SystemExit("Candidate corpus is not in ascending original-ID order")
if candidate_ids & human_queue_ids:
    raise SystemExit("Human-review queue record found in candidate corpus")

# Validate no REMOVE or REVIEW decision exists among candidate source rows.
candidate_manual_decision_counts = Counter(
    manual_by_id[line_id]["decision"] if line_id in manual_by_id else "NO_MANUAL_ROW"
    for line_id in candidate_ids
)
if (
    candidate_manual_decision_counts["REMOVE"] != 0
    or candidate_manual_decision_counts["REVIEW"] != 0
):
    raise SystemExit(
        f"REMOVE/REVIEW row present in candidate: {candidate_manual_decision_counts}"
    )
if candidate_manual_decision_counts != {
    "KEEP": 100,
    "UNDECIDED": 2863,
    "NO_MANUAL_ROW": 20848,
}:
    raise SystemExit(
        f"Unexpected candidate manual decision counts: {candidate_manual_decision_counts}"
    )

# Validate previously reviewed decisions for the four known exact-duplicate groups.
for pair in EXPECTED_DUPLICATE_GROUPS:
    for line_id in pair:
        manual_row = manual_by_id.get(line_id)
        if manual_row is None or manual_row["review_status"] != "REVIEWED" or manual_row["decision"] != "KEEP":
            raise SystemExit(
                f"Expected reviewed KEEP decision for known duplicate group line {line_id}"
            )
        if line_id not in candidate_by_id:
            raise SystemExit(
                f"Known reviewed KEEP duplicate line {line_id} missing from candidate corpus"
            )

# ---------------------------------------------------------------------------
# Exact-pair deduplication
# ---------------------------------------------------------------------------
exact_groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
for row in candidate_rows:
    exact_groups[(row["english"], row["urdu"])].append(row)

ordered_group_items = sorted(
    exact_groups.items(),
    key=lambda item: min(int(row["original_line_id"]) for row in item[1]),
)

duplicate_groups_found: list[dict] = []
training_rows: list[dict] = []

for (english, urdu), rows in ordered_group_items:
    ordered_rows = sorted(rows, key=lambda row: int(row["original_line_id"]))
    ids = [int(row["original_line_id"]) for row in ordered_rows]
    if len(ids) != len(set(ids)):
        raise SystemExit(f"Duplicate line ID within exact group: {ids}")
    canonical_row = ordered_rows[0]
    canonical_id = ids[0]
    duplicate_count = len(ids) - 1
    source_line_ids = ";".join(str(line_id) for line_id in ids)

    # All rows grouped by exact text must carry the exact same pair.
    for row in ordered_rows:
        if row["english"] != canonical_row["english"] or row["urdu"] != canonical_row["urdu"]:
            raise SystemExit(f"Exact group text inconsistency: {ids}")

    if duplicate_count > 0:
        duplicate_groups_found.append({
            "ids": ids,
            "canonical_id": canonical_id,
            "removed_ids": ids[1:],
            "english": english,
            "urdu": urdu,
            "source_line_ids": source_line_ids,
            "duplicate_count": duplicate_count,
            "prior_decisions": {
                line_id: manual_by_id[line_id]["decision"] for line_id in ids
            },
        })

    training_rows.append({
        "original_line_id": str(canonical_id),
        "english": canonical_row["english"],
        "urdu": canonical_row["urdu"],
        "source_line_ids": source_line_ids,
        "duplicate_count": str(duplicate_count),
    })

found_group_ids = [group["ids"] for group in duplicate_groups_found]
if found_group_ids != EXPECTED_DUPLICATE_GROUPS:
    raise SystemExit(f"Unexpected exact duplicate groups: {found_group_ids}")
if len(duplicate_groups_found) != 4:
    raise SystemExit("Expected exactly 4 exact-duplicate groups")
if sum(group["duplicate_count"] for group in duplicate_groups_found) != 4:
    raise SystemExit("Expected exactly 4 duplicate copies removed")
if len(training_rows) != EXPECTED_UNIQUE_ROWS:
    raise SystemExit(f"Expected {EXPECTED_UNIQUE_ROWS:,} unique training rows")
if len({(row["english"], row["urdu"]) for row in training_rows}) != len(training_rows):
    raise SystemExit("Exact duplicate pair remained in generated training rows")

# Every candidate source ID must appear in provenance exactly once.
provenance_ids: list[int] = []
for row in training_rows:
    source_ids = parse_source_id_string(row["source_line_ids"])
    canonical_id = int(row["original_line_id"])
    if source_ids[0] != canonical_id or canonical_id != min(source_ids):
        raise SystemExit(
            f"Canonical line ID is not the lowest source ID: {canonical_id} / {source_ids}"
        )
    if int(row["duplicate_count"]) != len(source_ids) - 1:
        raise SystemExit(f"duplicate_count mismatch at canonical line {canonical_id}")
    if not set(source_ids).issubset(candidate_ids):
        raise SystemExit(f"Provenance includes non-candidate ID at line {canonical_id}")
    provenance_ids.extend(source_ids)
if len(provenance_ids) != len(set(provenance_ids)):
    raise SystemExit("A source line ID appears in more than one provenance group")
if set(provenance_ids) != candidate_ids:
    raise SystemExit("Provenance does not account for every candidate line ID")

# ---------------------------------------------------------------------------
# Write output CSV
# ---------------------------------------------------------------------------
OUTPUT_TRAINING_CSV.parent.mkdir(parents=True, exist_ok=True)
with OUTPUT_TRAINING_CSV.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=TRAINING_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(training_rows)

# ---------------------------------------------------------------------------
# Read back and validate output CSV
# ---------------------------------------------------------------------------
saved_fieldnames, saved_rows = read_csv(OUTPUT_TRAINING_CSV)
if saved_fieldnames != TRAINING_COLUMNS:
    raise SystemExit("training_corpus_unique.csv failed schema validation")
if len(saved_rows) != EXPECTED_UNIQUE_ROWS:
    raise SystemExit("training_corpus_unique.csv row count changed on read-back")

saved_canonical_ids = [int(row["original_line_id"]) for row in saved_rows]
if saved_canonical_ids != sorted(saved_canonical_ids):
    raise SystemExit("training_corpus_unique.csv is not in ascending canonical-ID order")
if len(set(saved_canonical_ids)) != len(saved_canonical_ids):
    raise SystemExit("Duplicate canonical original_line_id in output")

saved_provenance_ids: list[int] = []
saved_pair_keys = []
saved_duplicate_total = 0
for row in saved_rows:
    canonical_id = int(row["original_line_id"])
    source_ids = parse_source_id_string(row["source_line_ids"])
    if source_ids[0] != canonical_id or canonical_id != min(source_ids):
        raise SystemExit(f"Output canonical ID mismatch at row {canonical_id}")
    if row["english"] != raw_english[canonical_id - 1] or row["urdu"] != raw_urdu[canonical_id - 1]:
        raise SystemExit(f"Output pair does not match raw corpus at canonical line {canonical_id}")
    for source_id in source_ids:
        if raw_english[source_id - 1] != row["english"] or raw_urdu[source_id - 1] != row["urdu"]:
            raise SystemExit(
                f"Output pair does not match raw corpus at provenance line {source_id}"
            )
    if row["duplicate_count"] != str(len(source_ids) - 1):
        raise SystemExit(f"Output duplicate_count mismatch at line {canonical_id}")
    saved_duplicate_total += int(row["duplicate_count"])
    saved_provenance_ids.extend(source_ids)
    saved_pair_keys.append((row["english"], row["urdu"]))

if len(set(saved_pair_keys)) != len(saved_pair_keys):
    raise SystemExit("Exact duplicate English-Urdu pair exists in unique training corpus")
if len(saved_provenance_ids) != len(set(saved_provenance_ids)):
    raise SystemExit("Duplicate source line ID across output provenance")
if set(saved_provenance_ids) != candidate_ids or len(saved_provenance_ids) != len(candidate_ids):
    raise SystemExit("Output provenance does not preserve every candidate line ID exactly once")
if saved_duplicate_total != 4:
    raise SystemExit("Output duplicate_count total must equal 4")

saved_by_canonical_id = {int(row["original_line_id"]): row for row in saved_rows}
for pair in EXPECTED_DUPLICATE_GROUPS:
    canonical_id = pair[0]
    removed_id = pair[1]
    row = saved_by_canonical_id.get(canonical_id)
    expected_source = f"{canonical_id};{removed_id}"
    if (
        row is None
        or row["source_line_ids"] != expected_source
        or row["duplicate_count"] != "1"
    ):
        raise SystemExit(f"Expected duplicate group not represented correctly: {pair}")
    if removed_id in saved_by_canonical_id:
        raise SystemExit(f"Removed duplicate copy still appears as canonical row: {removed_id}")

# Source safety must hold across every provenance ID, not just canonical rows.
for source_id in saved_provenance_ids:
    if source_id in human_queue_ids:
        raise SystemExit(f"Human-review queue ID entered training corpus: {source_id}")
    manual_row = manual_by_id.get(source_id)
    if manual_row is not None and manual_row["decision"] in {"REMOVE", "REVIEW"}:
        raise SystemExit(f"REMOVE/REVIEW source ID entered training corpus: {source_id}")
    preview_row = preview_by_id[source_id]
    if preview_row["proposed_final_dataset_status"] != "KEEP_PREVIEW":
        raise SystemExit(f"Non-KEEP_PREVIEW ID entered training corpus: {source_id}")

# ---------------------------------------------------------------------------
# Report statistics
# ---------------------------------------------------------------------------
POST_SNAPSHOT = snapshot_protected_files()
if PRE_SNAPSHOT != POST_SNAPSHOT:
    changed = [
        path for path in sorted(set(PRE_SNAPSHOT) | set(POST_SNAPSHOT))
        if PRE_SNAPSHOT.get(path) != POST_SNAPSHOT.get(path)
    ]
    raise SystemExit(f"Protected files changed during run: {changed}")
for rel_path, expected_hash in EXPECTED_INPUT_HASHES.items():
    actual_hash = sha256(PROJECT_ROOT / rel_path)
    if actual_hash != expected_hash:
        raise SystemExit(
            f"Post-run input integrity failure: {rel_path}: {actual_hash} != {expected_hash}"
        )

input_hash_rows = [
    (rel_path, expected_hash, sha256(PROJECT_ROOT / rel_path))
    for rel_path, expected_hash in EXPECTED_INPUT_HASHES.items()
]
output_hash = sha256(OUTPUT_TRAINING_CSV)

saved_manual_decision_counts = Counter(
    manual_by_id[line_id]["decision"] if line_id in manual_by_id else "NO_MANUAL_ROW"
    for line_id in saved_provenance_ids
)
canonical_manual_decision_counts = Counter(
    manual_by_id[line_id]["decision"] if line_id in manual_by_id else "NO_MANUAL_ROW"
    for line_id in saved_canonical_ids
)
duplicate_count_distribution = Counter(int(row["duplicate_count"]) for row in saved_rows)
reviewed_keep_duplicate_pairs_text = ", ".join(
    f"{a}/{b}" for a, b in EXPECTED_DUPLICATE_GROUPS
)
removed_duplicate_ids = sorted(group["ids"][1] for group in duplicate_groups_found)
canonical_duplicate_ids = sorted(group["canonical_id"] for group in duplicate_groups_found)

generated_date = date.today().isoformat()
lines: list[str] = []
w = lines.append

w("# Phase 6 — Final Unique Training Corpus Report")
w("")
w(f"- **Generated:** {generated_date} by `scripts/create_unique_training_corpus.py`")
w("- **Phase:** 6 — Exact-pair deduplication into the final unique training corpus (no normalization, tokenization, splitting, or training)")
w("- **Source:** `data/processed/candidate_parallel_corpus.csv` (read-only; unchanged)")
w("- **Outputs created:**")
w("  - `data/processed/training_corpus_unique.csv` — final exact-pair-deduplicated training corpus with provenance")
w("  - `reports/training_corpus_unique_report.md` — this report")
w("- **Not done:** no text normalization, no tokenization, no dataset split, no translation repair, no model training; no source file modified.")
w("")

w("## 1. Executive Summary")
w("")
w("| Metric | Value |")
w("|---|---:|")
w(f"| Candidate input rows | {EXPECTED_CANDIDATE_ROWS:,} |")
w(f"| Exact duplicate English–Urdu groups identified | {len(duplicate_groups_found)} |")
w(f"| Duplicate copies removed | **{len(removed_duplicate_ids)}** |")
w(f"| **Unique training corpus rows** | **{len(saved_rows):,}** |")
w(f"| Source line IDs preserved in `source_line_ids` | {len(saved_provenance_ids):,} |")
w(f"| Output columns | {len(TRAINING_COLUMNS)} |")
w("")
w(f"Accounting: **{EXPECTED_CANDIDATE_ROWS:,} candidate rows − {len(removed_duplicate_ids)} duplicate copies = {len(saved_rows):,} unique training rows**. Every one of the {EXPECTED_CANDIDATE_ROWS:,} candidate line IDs is preserved exactly once in the provenance column.")
w("")

w("## 2. Exact Pair Deduplication")
w("")
w("**Rule:** group candidate rows by exact equality of both `english` and `urdu` (no normalization). For each group, retain the row with the **lowest `original_line_id`** as canonical, record all source IDs ascending in `source_line_ids` separated by `;`, and set `duplicate_count` to the number of duplicate copies removed for that pair (`group size − 1`; `0` for a singleton pair).")
w("")
w("| Group | Canonical `original_line_id` | Duplicate copy removed | `source_line_ids` | `duplicate_count` | Prior manual decisions |")
w("|---|---:|---:|---|---:|---|")
for index, group in enumerate(duplicate_groups_found, 1):
    decisions = "; ".join(
        f"{line_id}: {decision}" for line_id, decision in sorted(group["prior_decisions"].items())
    )
    w(f"| {index} | {group['canonical_id']} | {', '.join(str(i) for i in group['removed_ids'])} | `{group['source_line_ids']}` | {group['duplicate_count']} | {decisions} |")
w("")
w("### Specifically verified reviewed-KEEP groups")
w("")
w("| Canonical | Duplicate copy | English | Urdu | Source provenance |")
w("|---:|---:|---|---|---|")
for group in duplicate_groups_found:
    w(f"| {group['canonical_id']} | {', '.join(str(i) for i in group['removed_ids'])} | {group['english']} | {group['urdu']} | `{group['source_line_ids']}` |")
w("")
w(f"- All four groups are **{reviewed_keep_duplicate_pairs_text}**; every member is a finalized `REVIEWED/KEEP` record in `manual_review.csv`.")
w("- Both line IDs in each group are preserved in `source_line_ids`; deduplication only selects the lowest-ID row as the unique training row and does not modify or re-decide any `KEEP` decision in `manual_review.csv` or `candidate_parallel_corpus.csv`.")
w(f"- Removed duplicate copies (higher-ID members): {', '.join(str(i) for i in removed_duplicate_ids)}. Canonical rows retained for these groups: {', '.join(str(i) for i in canonical_duplicate_ids)}.")
w("")

w("## 3. Output Schema and Provenance")
w("")
w("`training_corpus_unique.csv` has exactly these five columns:")
w("")
w("| Column | Meaning |")
w("|---|---|")
w("| `original_line_id` | Lowest original line ID of the unique exact English–Urdu pair (the canonical ID). |")
w("| `english` | Exact original English sentence, unchanged from the candidate/raw corpus. |")
w("| `urdu` | Exact original Urdu sentence, unchanged from the candidate/raw corpus. |")
w("| `source_line_ids` | All candidate line IDs sharing this exact pair, ascending, semicolon-separated (single ID for non-duplicated pairs). |")
w("| `duplicate_count` | Number of duplicate copies removed for this pair: `0` for unique pairs, `1` for each of the four two-row groups. |")
w("")
w(f"Distribution of `duplicate_count`: " + ", ".join(f"`{count}` = {rows:,} rows" for count, rows in sorted(duplicate_count_distribution.items())) + f"; sum = **{saved_duplicate_total}** duplicate copies removed.")
w("")

w("## 4. Required Validation")
w("")
w("| # | Validation | Result | Evidence |")
w("|---:|---|---|---|")
w(f"| 1 | No duplicate exact English–Urdu pairs | **PASS** | Output has {len(saved_rows):,} rows and {len(set(saved_pair_keys)):,} distinct exact `(english, urdu)` pairs; 0 duplicate pairs remain. The 4 candidate duplicate groups were collapsed to 4 canonical rows. |")
w(f"| 2 | All retained pairs match the raw corpus | **PASS** | Every output English/Urdu pair exactly matches the raw corpus at its canonical ID and at every ID in `source_line_ids` ({len(saved_provenance_ids):,} provenance ID checks). |")
w(f"| 3 | Original line IDs are preserved | **PASS** | Union of `source_line_ids` equals all {EXPECTED_CANDIDATE_ROWS:,} candidate IDs with no duplicates or losses; {len(saved_rows):,} canonical IDs retained as rows and {len(removed_duplicate_ids)} higher-ID copies recorded in provenance; canonical ID equals minimum source ID; sum `duplicate_count` = {saved_duplicate_total}. |")
w(f"| 4 | No REMOVE or REVIEW records enter the corpus | **PASS** | Source candidate is entirely `KEEP_PREVIEW`; across all provenance IDs, manual decisions are KEEP 100, UNDECIDED 2,863, and no-manual-row 20,848, with REMOVE 0 and REVIEW 0. Human-review queue intersection = 0 IDs. The 4 removed duplicate copies are also reviewed KEEP records and remain in provenance. |")
w(f"| 5 | Previously reviewed decisions remain unchanged | **PASS** | `manual_review.csv` SHA-256 matches its expected value before/after; review counts remain KEEP 100, REMOVE 93, REVIEW 44, with 3,440 PENDING/UNDECIDED. Both members of all four reviewed-KEEP duplicate pairs remain unchanged in the source files. |")
w(f"| 6 | Original candidate corpus remains unchanged | **PASS** | `candidate_parallel_corpus.csv` SHA-256 matched before and after (`{EXPECTED_INPUT_HASHES['data/processed/candidate_parallel_corpus.csv']}`); row count remains {EXPECTED_CANDIDATE_ROWS:,}. |")
w(f"| 7 | Raw corpus files remain unchanged | **PASS** | Raw English and Urdu corpus SHA-256 hashes matched their expected values before/after; both retain {EXPECTED_RAW_COUNT:,} lines. Snapshot of {len(PRE_SNAPSHOT)} protected existing project files matched exactly before/after. |")
w("")

w("## 5. SHA-256 Input Verification")
w("")
w("| File | Expected SHA-256 | Actual SHA-256 (before and after) | Status |")
w("|---|---|---|---|")
for rel_path, expected_hash, actual_hash in input_hash_rows:
    w(f"| `{rel_path}` | `{expected_hash}` | `{actual_hash}` | **MATCH** |")
w("")
w(f"A before/after snapshot of all {len(PRE_SNAPSHOT)} protected existing project files (excluding the two Phase 6 outputs) matched exactly. The candidate corpus, manual review file, raw corpora, cleanup preview, and human review queue were not modified.")
w("")

w("## 6. Output Files")
w("")
w("| File | Rows | Columns | SHA-256 |")
w("|---|---:|---:|---|")
w(f"| `data/processed/training_corpus_unique.csv` | {len(saved_rows):,} | {len(TRAINING_COLUMNS)} | `{output_hash}` |")
w("| `reports/training_corpus_unique_report.md` | — | — | — |")
w("")

w("## 7. Constraints and Reproducibility")
w("")
w("- **Exact text preserved:** no Unicode normalization, punctuation editing, spelling correction, tokenization, lowercasing, or translation repair was applied. `english` and `urdu` are exact copies from the candidate corpus.")
w("- **No splitting or training:** no train/validation/test split was created; no tokenizer, vocabulary, or model was built or trained.")
w("- **Provenance-complete:** every candidate line ID appears in exactly one `source_line_ids` value; the candidate corpus can be reconstructed from the training corpus by expanding `source_line_ids`.")
w("- **Reproducible:** rerunning `python3 scripts/create_unique_training_corpus.py` deterministically verifies input hashes, applies the same rule, writes the outputs, validates them, and verifies all protected files are unchanged.")
w("")

report_text = "\n".join(lines) + "\n"
OUTPUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT_REPORT.write_text(report_text, encoding="utf-8")

# Final post-report integrity checks.
FINAL_SNAPSHOT = snapshot_protected_files()
if FINAL_SNAPSHOT != PRE_SNAPSHOT:
    raise SystemExit("Protected files changed during report generation")
for rel_path, expected_hash in EXPECTED_INPUT_HASHES.items():
    if sha256(PROJECT_ROOT / rel_path) != expected_hash:
        raise SystemExit(f"Final input integrity failure: {rel_path}")

report_saved = OUTPUT_REPORT.read_text(encoding="utf-8")
for token in [
    "Unique training corpus rows",
    "23,807",
    "23,811",
    reviewed_keep_duplicate_pairs_text,
    "**PASS**",
    "no normalization",
    "No duplicate exact",
    "SHA-256",
]:
    if token not in report_saved:
        raise SystemExit(f"Validation report missing expected content: {token}")

print("Phase 6 unique training corpus creation complete")
print(f"  Source candidate rows: {EXPECTED_CANDIDATE_ROWS:,}")
print(f"  Exact duplicate groups found: {len(duplicate_groups_found)}")
print(f"    groups: {reviewed_keep_duplicate_pairs_text}")
print(f"  Duplicate copies removed: {len(removed_duplicate_ids)}")
print(f"  Unique training corpus rows: {len(saved_rows):,}")
print(f"  Provenance source IDs preserved: {len(saved_provenance_ids):,}")
print(f"  Manual decision counts across provenance: {dict(saved_manual_decision_counts)}")
print(f"  Manual decision counts across canonical rows: {dict(canonical_manual_decision_counts)}")
print(f"  Input hashes verified; protected existing files unchanged: {len(FINAL_SNAPSHOT)}")
print(f"  Outputs created:")
print(f"    {OUTPUT_TRAINING_CSV.relative_to(PROJECT_ROOT)}")
print(f"    {OUTPUT_REPORT.relative_to(PROJECT_ROOT)}")
