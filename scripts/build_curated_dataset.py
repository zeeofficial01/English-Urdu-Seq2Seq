#!/usr/bin/env python3
"""Phase 5: build curated, reversible dataset partitions from the cleaned preview.

Inputs (read only):
  - data/raw/english-urdu-corpus/english-corpus.txt
  - data/raw/english-urdu-corpus/urdu-corpus.txt
  - data/processed/manual_review.csv          (authoritative human decisions)
  - data/processed/cleanup_preview.csv        (Phase 4 dry-run annotations)
  - data/processed/human_review_queue.csv     (205 unresolved human-review rows)

Outputs created by this script:
  - data/processed/candidate_parallel_corpus.csv
  - data/processed/held_for_manual_review.csv
  - data/processed/excluded_records.csv
  - reports/curated_dataset_report.md

The three CSV partitions are disjoint and together account for every original
line ID exactly once. Original IDs and exact English/Urdu strings are preserved.
No raw file, manual decision, preview file, or queue file is modified. No
translation is repaired, no training split is made, and no model is trained.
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
CLEANUP_PREVIEW_CSV = DATA_PROCESSED / "cleanup_preview.csv"
HUMAN_REVIEW_QUEUE_CSV = DATA_PROCESSED / "human_review_queue.csv"

OUTPUT_CANDIDATE_CSV = DATA_PROCESSED / "candidate_parallel_corpus.csv"
OUTPUT_HELD_CSV = DATA_PROCESSED / "held_for_manual_review.csv"
OUTPUT_EXCLUDED_CSV = DATA_PROCESSED / "excluded_records.csv"
OUTPUT_REPORT = REPORTS_DIR / "curated_dataset_report.md"

EXPECTED_INPUT_HASHES = {
    "data/raw/english-urdu-corpus/english-corpus.txt": "f26112d13df029aff85c983fd3b3c844fdfa5631ce5ec448b84b654cdb55d439",
    "data/raw/english-urdu-corpus/urdu-corpus.txt": "fae76904bb6299fb72316b6bccb2f291daa06cd8a4b4599f4dfcceabeecb2da1",
    "data/processed/manual_review.csv": "7022a1b2d9624b70de2e6b4c4ecd3d3aaed7bde9c9920daeff079432e6a2229f",
    "data/processed/cleanup_preview.csv": "9f6112ff830906716db74a62fcc013b4037bf494cdb7660152527735912d4ddf",
    "data/processed/human_review_queue.csv": "d20a11fe2cf26816c7eb36aac5d1b51f4d4b660462c4d399601bc2434a9eecff",
}

EXPECTED_RAW_COUNT = 24525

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

HELD_COLUMNS = [
    "original_line_id", "english", "urdu", "hold_status", "hold_basis",
    "preview_action", "source_group", "hold_group", "hold_group_priority",
    "queue_item_id", "queue_order", "review_focus", "manual_review_status",
    "manual_decision", "reviewer_notes", "issue_categories", "severity",
    "primary_assessment_category", "human_review_queues_source",
    "also_in_duplicate_variation_queue", "context_risk_level",
    "context_reviewed_ids", "context_reviewed_decisions", "context_review_note",
    "suggested_disposition", "canonical_survivor",
    "proposed_canonical_line_id", "exact_pair_group_id", "formatting_group_id",
    "rationale",
]

EXCLUDED_COLUMNS = [
    "original_line_id", "english", "urdu", "exclusion_status",
    "exclusion_basis", "exclusion_rule", "preview_action", "source_group",
    "manual_review_status", "manual_decision", "reviewer_notes",
    "issue_categories", "severity", "primary_assessment_category",
    "mechanical_rule", "r1_proposed_removal", "r2_additional_proposed_removal",
    "canonical_survivor", "exact_pair_group_id", "exact_pair_role",
    "formatting_group_id", "formatting_group_type", "formatting_role_after_r1",
    "proposed_canonical_line_id", "rationale",
]

REVIEW_GROUP_ORDER = [
    "CLEAR_DEFECTS",
    "SEMANTIC_MISMATCHES",
    "MIXED_SCRIPT_ISSUES",
    "CONTEXT_DEPENDENT_TRANSLATIONS",
    "REMAINING_DUPLICATE_TRANSLATION_VARIATIONS",
]

INCLUSION_BASIS = {
    "KEEP_UNFLAGGED": "UNFLAGGED_NON_CANDIDATE",
    "KEEP_PREVIOUSLY_REVIEWED_KEEP": "REVIEWED_KEEP",
    "KEEP_PROPOSED_SAFE": "SAFE_PENDING_SURVIVOR",
}

HOLD_BASIS = {
    "HOLD_PREVIOUSLY_REVIEWED_REVIEW": "PRIOR_REVIEWED_REVIEW",
    "HOLD_HUMAN_REVIEW": "HUMAN_REVIEW_QUEUE",
}

EXCLUSION_BASIS_AND_RULE = {
    "EXCLUDE_PREVIOUSLY_REVIEWED_REMOVE": ("PRIOR_REVIEWED_REMOVE", "REVIEWED_REMOVE"),
    "REMOVE_PROPOSED_R1": ("R1_EXACT_DUPLICATE_COPY", "R1"),
    "REMOVE_PROPOSED_R2": ("R2_ADDITIONAL_FORMATTING_COPY", "R2"),
}

EXPECTED_REVIEWED_DUPLICATE_PAIRS = [
    (692, 14366),
    (2518, 19425),
    (4153, 7844),
    (7597, 20465),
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


def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def id_list(ids) -> str:
    return ", ".join(str(i) for i in sorted(int(x) for x in ids))


def snapshot_protected_files() -> dict[str, str]:
    excluded = {
        OUTPUT_CANDIDATE_CSV.relative_to(PROJECT_ROOT).as_posix(),
        OUTPUT_HELD_CSV.relative_to(PROJECT_ROOT).as_posix(),
        OUTPUT_EXCLUDED_CSV.relative_to(PROJECT_ROOT).as_posix(),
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
manual_ids = [int(row["original_line_id"]) for row in manual_rows]
if len(manual_rows) != 3677 or len(set(manual_ids)) != 3677 or manual_ids != sorted(manual_ids):
    raise SystemExit("manual_review.csv must contain 3,677 unique ascending IDs")
manual_reviewed_counts = Counter(
    row["decision"] for row in manual_rows if row["review_status"] == "REVIEWED"
)
manual_pending = [row for row in manual_rows if row["review_status"] == "PENDING"]
if manual_reviewed_counts != {"KEEP": 100, "REMOVE": 93, "REVIEW": 44}:
    raise SystemExit(f"Unexpected reviewed decision counts: {manual_reviewed_counts}")
if len(manual_pending) != 3440 or any(row["decision"] != "UNDECIDED" for row in manual_pending):
    raise SystemExit("Expected 3,440 PENDING / UNDECIDED manual rows")
for line_id, row in manual_by_id.items():
    if line_id < 1 or line_id > EXPECTED_RAW_COUNT:
        raise SystemExit(f"Manual row ID out of range: {line_id}")
    if row["english"] != raw_english[line_id - 1] or row["urdu"] != raw_urdu[line_id - 1]:
        raise SystemExit(f"Manual row {line_id} text differs from raw corpus")

preview_fieldnames, preview_rows = read_csv(CLEANUP_PREVIEW_CSV)
if preview_fieldnames != PREVIEW_COLUMNS:
    raise SystemExit("Unexpected cleanup_preview.csv columns")
if len(preview_rows) != EXPECTED_RAW_COUNT:
    raise SystemExit("cleanup_preview.csv must contain 24,525 rows")
preview_by_id: dict[int, dict] = {}
for position, row in enumerate(preview_rows, 1):
    line_id = int(row["original_line_id"])
    if line_id != position:
        raise SystemExit(f"cleanup_preview.csv line order mismatch at row {position}")
    if row["english"] != raw_english[line_id - 1] or row["urdu"] != raw_urdu[line_id - 1]:
        raise SystemExit(f"cleanup_preview.csv text differs from raw at line {line_id}")
    preview_by_id[line_id] = row

    manual_row = manual_by_id.get(line_id)
    if manual_row is None:
        required = {
            "source_group": "UNFLAGGED_NON_CANDIDATE",
            "manual_review_status": "NOT_CANDIDATE",
            "existing_decision": "",
            "existing_reviewer_notes": "",
            "issue_categories": "",
            "severity": "",
            "proposed_action": "KEEP_UNFLAGGED",
            "proposed_final_dataset_status": "KEEP_PREVIEW",
        }
    else:
        for preview_field, manual_field in (
            ("manual_review_status", "review_status"),
            ("existing_decision", "decision"),
            ("existing_reviewer_notes", "reviewer_notes"),
            ("issue_categories", "issue_categories"),
            ("severity", "severity"),
        ):
            if row[preview_field] != manual_row[manual_field]:
                raise SystemExit(
                    f"Preview does not preserve {manual_field} at line {line_id}"
                )
        if manual_row["review_status"] == "REVIEWED":
            expected_action, expected_status = {
                "KEEP": ("KEEP_PREVIOUSLY_REVIEWED_KEEP", "KEEP_PREVIEW"),
                "REMOVE": ("EXCLUDE_PREVIOUSLY_REVIEWED_REMOVE", "REMOVE_PREVIEW"),
                "REVIEW": ("HOLD_PREVIOUSLY_REVIEWED_REVIEW", "HOLD_PREVIEW"),
            }[manual_row["decision"]]
            required = {
                "source_group": "PREVIOUSLY_REVIEWED",
                "proposed_action": expected_action,
                "proposed_final_dataset_status": expected_status,
            }
        else:
            required = {"source_group": "PENDING_ASSESSED"}
            if row["proposed_final_dataset_status"] not in {
                "KEEP_PREVIEW", "HOLD_PREVIEW", "REMOVE_PREVIEW"
            }:
                raise SystemExit(f"Invalid preview status at line {line_id}")
    for field, expected_value in required.items():
        if row[field] != expected_value:
            raise SystemExit(
                f"Preview field mismatch at line {line_id}: {field}={row[field]!r} "
                f"!= {expected_value!r}"
            )

preview_action_counts = Counter(row["proposed_action"] for row in preview_rows)
expected_action_counts = {
    "KEEP_UNFLAGGED": 20848,
    "KEEP_PREVIOUSLY_REVIEWED_KEEP": 100,
    "EXCLUDE_PREVIOUSLY_REVIEWED_REMOVE": 93,
    "HOLD_PREVIOUSLY_REVIEWED_REVIEW": 44,
    "REMOVE_PROPOSED_R1": 353,
    "REMOVE_PROPOSED_R2": 19,
    "HOLD_HUMAN_REVIEW": 205,
    "KEEP_PROPOSED_SAFE": 2863,
}
if preview_action_counts != expected_action_counts:
    raise SystemExit(f"Unexpected preview action counts: {preview_action_counts}")

preview_status_counts = Counter(
    row["proposed_final_dataset_status"] for row in preview_rows
)
if preview_status_counts != {
    "KEEP_PREVIEW": 23811,
    "HOLD_PREVIEW": 249,
    "REMOVE_PREVIEW": 465,
}:
    raise SystemExit(f"Unexpected preview status counts: {preview_status_counts}")

queue_fieldnames, queue_rows = read_csv(HUMAN_REVIEW_QUEUE_CSV)
if queue_fieldnames != QUEUE_COLUMNS:
    raise SystemExit("Unexpected human_review_queue.csv columns")
if len(queue_rows) != 205:
    raise SystemExit("human_review_queue.csv must contain 205 rows")
queue_by_id: dict[int, dict] = {}
for position, row in enumerate(queue_rows, 1):
    line_id = int(row["original_line_id"])
    if row["queue_item_id"] != f"HRQ_{position:03d}" or int(row["queue_order"]) != position:
        raise SystemExit(f"Queue order/item mismatch at row {position}")
    if line_id in queue_by_id:
        raise SystemExit(f"Duplicate queue ID: {line_id}")
    if line_id not in manual_by_id or manual_by_id[line_id]["review_status"] != "PENDING":
        raise SystemExit(f"Queue row {line_id} is not a PENDING manual row")
    if row["review_status"] != "PENDING" or row["decision"] != "UNDECIDED":
        raise SystemExit(f"Queue row {line_id} changed PENDING/UNDECIDED status")
    if row["english"] != raw_english[line_id - 1] or row["urdu"] != raw_urdu[line_id - 1]:
        raise SystemExit(f"Queue row {line_id} text differs from raw corpus")
    preview_row = preview_by_id[line_id]
    if (
        preview_row["proposed_action"] != "HOLD_HUMAN_REVIEW"
        or preview_row["proposed_final_dataset_status"] != "HOLD_PREVIEW"
        or preview_row["human_review_required"] != "YES"
        or preview_row["human_review_group"] != row["review_group"]
    ):
        raise SystemExit(f"Queue row {line_id} conflicts with cleanup preview")
    queue_by_id[line_id] = row

queue_group_counts = Counter(row["review_group"] for row in queue_rows)
if queue_group_counts != {
    "CLEAR_DEFECTS": 3,
    "SEMANTIC_MISMATCHES": 55,
    "MIXED_SCRIPT_ISSUES": 22,
    "CONTEXT_DEPENDENT_TRANSLATIONS": 29,
    "REMAINING_DUPLICATE_TRANSLATION_VARIATIONS": 96,
}:
    raise SystemExit(f"Unexpected queue group counts: {queue_group_counts}")

# Mechanical-rule and canonical-survivor sets from the Phase 4 preview.
r1_ids = {
    int(row["original_line_id"]) for row in preview_rows
    if row["r1_proposed_removal"] == "YES"
}
r2_ids = {
    int(row["original_line_id"]) for row in preview_rows
    if row["r2_additional_proposed_removal"] == "YES"
}
mechanical_removal_ids = r1_ids | r2_ids
canonical_ids = {
    int(row["original_line_id"]) for row in preview_rows
    if row["canonical_survivor"] == "YES"
}
human_ids = set(queue_by_id)
reviewed_keep_ids = {
    int(row["original_line_id"]) for row in manual_rows
    if row["review_status"] == "REVIEWED" and row["decision"] == "KEEP"
}
reviewed_remove_ids = {
    int(row["original_line_id"]) for row in manual_rows
    if row["review_status"] == "REVIEWED" and row["decision"] == "REMOVE"
}
reviewed_review_ids = {
    int(row["original_line_id"]) for row in manual_rows
    if row["review_status"] == "REVIEWED" and row["decision"] == "REVIEW"
}
if len(r1_ids) != 353 or len(r2_ids) != 19 or len(mechanical_removal_ids) != 372:
    raise SystemExit("Unexpected R1/R2 removal counts")
if r1_ids & r2_ids:
    raise SystemExit("R1 and R2 removal sets overlap")
if len(canonical_ids) != 350:
    raise SystemExit("Expected 350 canonical survivors")
if mechanical_removal_ids & canonical_ids:
    raise SystemExit("A proposed removal is also a canonical survivor")
if human_ids & mechanical_removal_ids or human_ids & (
    reviewed_keep_ids | reviewed_remove_ids | reviewed_review_ids
):
    raise SystemExit("Human queue overlaps removals or reviewed rows")
if (mechanical_removal_ids & (reviewed_keep_ids | reviewed_remove_ids | reviewed_review_ids)):
    raise SystemExit("Mechanical removals overlap reviewed rows")
if preview_by_id[next(iter(human_ids))]["human_review_required"] != "YES":
    raise SystemExit("Human queue not reflected in preview")
preview_human_ids = {
    int(row["original_line_id"]) for row in preview_rows
    if row["human_review_required"] == "YES"
}
if preview_human_ids != human_ids:
    raise SystemExit("Preview human-review IDs differ from human_review_queue.csv")

# ---------------------------------------------------------------------------
# Candidate exact-duplicate audit
# ---------------------------------------------------------------------------
# R1/R2 canonical exact pairs must be unique. The only repeated exact pairs
# that remain in the candidate partition are pre-existing reviewed KEEP pairs
# explicitly approved by the human reviewer; they are not R1/R2 canonicals and
# are retained so that manual_review.csv remains authoritative.
candidate_preview = [
    row for row in preview_rows if row["proposed_final_dataset_status"] == "KEEP_PREVIEW"
]
candidate_exact_groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
for row in candidate_preview:
    candidate_exact_groups[(row["english"], row["urdu"])].append(row)
duplicate_candidate_groups = sorted(
    (rows for rows in candidate_exact_groups.values() if len(rows) > 1),
    key=lambda rows: min(int(r["original_line_id"]) for r in rows),
)
duplicate_candidate_pair_groups = [
    sorted(int(r["original_line_id"]) for r in rows) for rows in duplicate_candidate_groups
]
if duplicate_candidate_pair_groups != [sorted(pair) for pair in EXPECTED_REVIEWED_DUPLICATE_PAIRS]:
    raise SystemExit(
        f"Unexpected candidate exact-duplicate groups: {duplicate_candidate_pair_groups}"
    )
for rows in duplicate_candidate_groups:
    if len(rows) != 2:
        raise SystemExit("Expected exactly two rows in each reviewed-KEEP duplicate group")
    for row in rows:
        line_id = int(row["original_line_id"])
        manual_row = manual_by_id[line_id]
        if (
            row["proposed_action"] != "KEEP_PREVIOUSLY_REVIEWED_KEEP"
            or manual_row["review_status"] != "REVIEWED"
            or manual_row["decision"] != "KEEP"
            or row["canonical_survivor"] != "NO"
        ):
            raise SystemExit(
                f"Non-reviewed-KEEP exact duplicate remained in candidate at line {line_id}"
            )

candidate_canonical_rows = [
    row for row in candidate_preview if row["canonical_survivor"] == "YES"
]
candidate_canonical_pair_counts = Counter(
    (row["english"], row["urdu"]) for row in candidate_canonical_rows
)
if any(count > 1 for count in candidate_canonical_pair_counts.values()):
    raise SystemExit("Repeated R1/R2 canonical exact pair in candidate partition")
if len(candidate_canonical_rows) != 345:
    raise SystemExit("Expected 345 canonical survivors in candidate partition")

reviewed_duplicate_peer_ids: dict[int, list[int]] = {}
for rows in duplicate_candidate_groups:
    ids = sorted(int(r["original_line_id"]) for r in rows)
    for line_id in ids:
        reviewed_duplicate_peer_ids[line_id] = [i for i in ids if i != line_id]
if len(reviewed_duplicate_peer_ids) != 8:
    raise SystemExit("Expected 8 reviewed-KEEP exact-duplicate rows")

# ---------------------------------------------------------------------------
# Build the three curated partitions
# ---------------------------------------------------------------------------
candidate_rows: list[dict] = []
held_rows: list[dict] = []
excluded_rows: list[dict] = []

for row in preview_rows:
    line_id = int(row["original_line_id"])
    status = row["proposed_final_dataset_status"]
    action = row["proposed_action"]
    common = {
        "original_line_id": str(line_id),
        "english": row["english"],
        "urdu": row["urdu"],
        "preview_action": action,
        "source_group": row["source_group"],
        "manual_review_status": row["manual_review_status"],
        "manual_decision": row["existing_decision"],
        "reviewer_notes": row["existing_reviewer_notes"],
        "issue_categories": row["issue_categories"],
        "severity": row["severity"],
        "primary_assessment_category": row["primary_assessment_category"],
        "canonical_survivor": row["canonical_survivor"],
        "proposed_canonical_line_id": row["proposed_canonical_line_id"],
        "exact_pair_group_id": row["exact_pair_group_id"],
        "formatting_group_id": row["formatting_group_id"],
        "rationale": row["rationale"],
    }

    if status == "KEEP_PREVIEW":
        if action not in INCLUSION_BASIS:
            raise SystemExit(f"Unsupported candidate action at line {line_id}: {action}")
        if line_id in human_ids or line_id in mechanical_removal_ids:
            raise SystemExit(f"Unsafe row leaked into candidate at line {line_id}")
        manual_row = manual_by_id.get(line_id)
        if manual_row is not None:
            if manual_row["review_status"] == "REVIEWED" and manual_row["decision"] != "KEEP":
                raise SystemExit(f"Non-KEEP reviewed row leaked into candidate at line {line_id}")
            if manual_row["review_status"] == "PENDING" and line_id in human_ids:
                raise SystemExit(f"Human-review row leaked into candidate at line {line_id}")
        candidate_rows.append({
            "original_line_id": common["original_line_id"],
            "english": common["english"],
            "urdu": common["urdu"],
            "inclusion_status": "CANDIDATE_SAFE",
            "inclusion_basis": INCLUSION_BASIS[action],
            "preview_action": common["preview_action"],
            "source_group": common["source_group"],
            "manual_review_status": common["manual_review_status"],
            "manual_decision": common["manual_decision"],
            "reviewer_notes": common["reviewer_notes"],
            "issue_categories": common["issue_categories"],
            "severity": common["severity"],
            "primary_assessment_category": common["primary_assessment_category"],
            "canonical_survivor": common["canonical_survivor"],
            "proposed_canonical_line_id": common["proposed_canonical_line_id"],
            "exact_pair_group_id": common["exact_pair_group_id"],
            "formatting_group_id": common["formatting_group_id"],
            "reviewed_keep_exact_duplicate": (
                "YES" if line_id in reviewed_duplicate_peer_ids else "NO"
            ),
            "reviewed_keep_duplicate_peer_ids": ";".join(
                str(i) for i in reviewed_duplicate_peer_ids.get(line_id, [])
            ),
            "rationale": common["rationale"],
        })
        continue

    if status == "HOLD_PREVIEW":
        if action not in HOLD_BASIS:
            raise SystemExit(f"Unsupported hold action at line {line_id}: {action}")
        base_held = {
            "original_line_id": common["original_line_id"],
            "english": common["english"],
            "urdu": common["urdu"],
            "hold_status": "HELD_FOR_MANUAL_REVIEW",
            "hold_basis": HOLD_BASIS[action],
            "preview_action": common["preview_action"],
            "source_group": common["source_group"],
            "manual_review_status": common["manual_review_status"],
            "manual_decision": common["manual_decision"],
            "reviewer_notes": common["reviewer_notes"],
            "issue_categories": common["issue_categories"],
            "severity": common["severity"],
            "primary_assessment_category": common["primary_assessment_category"],
            "canonical_survivor": common["canonical_survivor"],
            "proposed_canonical_line_id": common["proposed_canonical_line_id"],
            "exact_pair_group_id": common["exact_pair_group_id"],
            "formatting_group_id": common["formatting_group_id"],
        }
        if action == "HOLD_HUMAN_REVIEW":
            queue_row = queue_by_id.get(line_id)
            if queue_row is None:
                raise SystemExit(f"Human hold missing from queue at line {line_id}")
            base_held.update({
                "hold_group": queue_row["review_group"],
                "hold_group_priority": queue_row["review_group_priority"],
                "queue_item_id": queue_row["queue_item_id"],
                "queue_order": queue_row["queue_order"],
                "review_focus": queue_row["review_focus"],
                "human_review_queues_source": queue_row["human_review_queues_source"],
                "also_in_duplicate_variation_queue": queue_row[
                    "also_in_duplicate_variation_queue"
                ],
                "context_risk_level": queue_row["context_risk_level"],
                "context_reviewed_ids": queue_row["context_reviewed_ids"],
                "context_reviewed_decisions": queue_row["context_reviewed_decisions"],
                "context_review_note": queue_row["context_review_note"],
                "suggested_disposition": queue_row["suggested_disposition"],
                "rationale": queue_row["human_review_rationale"],
            })
        else:
            if line_id in human_ids or line_id not in reviewed_review_ids:
                raise SystemExit(f"Prior REVIEW hold mismatch at line {line_id}")
            base_held.update({
                "hold_group": "PRIOR_REVIEWED_REVIEW",
                "hold_group_priority": "",
                "queue_item_id": "",
                "queue_order": "",
                "review_focus": (
                    "Previously finalized manual REVIEW decision; remains held without change."
                ),
                "human_review_queues_source": "",
                "also_in_duplicate_variation_queue": "",
                "context_risk_level": "",
                "context_reviewed_ids": "",
                "context_reviewed_decisions": "",
                "context_review_note": "",
                "suggested_disposition": "",
                "rationale": common["rationale"],
            })
        held_rows.append(base_held)
        continue

    if status == "REMOVE_PREVIEW":
        if action not in EXCLUSION_BASIS_AND_RULE:
            raise SystemExit(f"Unsupported exclusion action at line {line_id}: {action}")
        exclusion_basis, exclusion_rule = EXCLUSION_BASIS_AND_RULE[action]
        if line_id in human_ids:
            raise SystemExit(f"Human-review row leaked into exclusion at line {line_id}")
        excluded_rows.append({
            "original_line_id": common["original_line_id"],
            "english": common["english"],
            "urdu": common["urdu"],
            "exclusion_status": "EXCLUDED",
            "exclusion_basis": exclusion_basis,
            "exclusion_rule": exclusion_rule,
            "preview_action": common["preview_action"],
            "source_group": common["source_group"],
            "manual_review_status": common["manual_review_status"],
            "manual_decision": common["manual_decision"],
            "reviewer_notes": common["reviewer_notes"],
            "issue_categories": common["issue_categories"],
            "severity": common["severity"],
            "primary_assessment_category": common["primary_assessment_category"],
            "mechanical_rule": row["mechanical_rule"],
            "r1_proposed_removal": row["r1_proposed_removal"],
            "r2_additional_proposed_removal": row["r2_additional_proposed_removal"],
            "canonical_survivor": common["canonical_survivor"],
            "exact_pair_group_id": row["exact_pair_group_id"],
            "exact_pair_role": row["exact_pair_role"],
            "formatting_group_id": row["formatting_group_id"],
            "formatting_group_type": row["formatting_group_type"],
            "formatting_role_after_r1": row["formatting_role_after_r1"],
            "proposed_canonical_line_id": row["proposed_canonical_line_id"],
            "rationale": common["rationale"],
        })
        continue

    raise SystemExit(f"Unknown preview status at line {line_id}: {status}")

if len(candidate_rows) != 23811 or len(held_rows) != 249 or len(excluded_rows) != 465:
    raise SystemExit("Unexpected partition row counts before writing")

write_csv(OUTPUT_CANDIDATE_CSV, CANDIDATE_COLUMNS, candidate_rows)
write_csv(OUTPUT_HELD_CSV, HELD_COLUMNS, held_rows)
write_csv(OUTPUT_EXCLUDED_CSV, EXCLUDED_COLUMNS, excluded_rows)

# ---------------------------------------------------------------------------
# Read back and validate the three generated CSV files
# ---------------------------------------------------------------------------
saved_candidate_fields, saved_candidate = read_csv(OUTPUT_CANDIDATE_CSV)
saved_held_fields, saved_held = read_csv(OUTPUT_HELD_CSV)
saved_excluded_fields, saved_excluded = read_csv(OUTPUT_EXCLUDED_CSV)

if saved_candidate_fields != CANDIDATE_COLUMNS:
    raise SystemExit("candidate_parallel_corpus.csv failed schema validation")
if saved_held_fields != HELD_COLUMNS:
    raise SystemExit("held_for_manual_review.csv failed schema validation")
if saved_excluded_fields != EXCLUDED_COLUMNS:
    raise SystemExit("excluded_records.csv failed schema validation")
if (len(saved_candidate), len(saved_held), len(saved_excluded)) != (23811, 249, 465):
    raise SystemExit("Generated CSV row counts changed on read-back")

candidate_ids = [int(row["original_line_id"]) for row in saved_candidate]
held_ids = [int(row["original_line_id"]) for row in saved_held]
excluded_ids = [int(row["original_line_id"]) for row in saved_excluded]

if candidate_ids != sorted(candidate_ids) or held_ids != sorted(held_ids) or excluded_ids != sorted(excluded_ids):
    raise SystemExit("Output partitions are not in ascending original-ID order")
if len(set(candidate_ids)) != len(candidate_ids):
    raise SystemExit("Duplicate ID in candidate_parallel_corpus.csv")
if len(set(held_ids)) != len(held_ids):
    raise SystemExit("Duplicate ID in held_for_manual_review.csv")
if len(set(excluded_ids)) != len(excluded_ids):
    raise SystemExit("Duplicate ID in excluded_records.csv")

candidate_id_set = set(candidate_ids)
held_id_set = set(held_ids)
excluded_id_set = set(excluded_ids)
if candidate_id_set & held_id_set or candidate_id_set & excluded_id_set or held_id_set & excluded_id_set:
    raise SystemExit("Curated dataset partitions overlap")
if candidate_id_set | held_id_set | excluded_id_set != set(range(1, EXPECTED_RAW_COUNT + 1)):
    raise SystemExit("Curated dataset partitions do not account for every original ID")

# Validate every output row: ID range, exact raw text, and exact manual fields.
def validate_output_rows(rows: list[dict], partition_name: str) -> None:
    for row in rows:
        line_id = int(row["original_line_id"])
        if line_id < 1 or line_id > EXPECTED_RAW_COUNT:
            raise SystemExit(f"{partition_name}: ID out of range: {line_id}")
        if row["english"] != raw_english[line_id - 1] or row["urdu"] != raw_urdu[line_id - 1]:
            raise SystemExit(f"{partition_name}: alignment/text mismatch at line {line_id}")
        manual_row = manual_by_id.get(line_id)
        if manual_row is None:
            if (
                row["manual_review_status"] != "NOT_CANDIDATE"
                or row["manual_decision"] != ""
                or row["reviewer_notes"] != ""
            ):
                raise SystemExit(f"{partition_name}: non-candidate fields altered at line {line_id}")
        else:
            for output_field, manual_field in (
                ("manual_review_status", "review_status"),
                ("manual_decision", "decision"),
                ("reviewer_notes", "reviewer_notes"),
                ("issue_categories", "issue_categories"),
                ("severity", "severity"),
            ):
                if row[output_field] != manual_row[manual_field]:
                    raise SystemExit(
                        f"{partition_name}: manual field {manual_field} changed at line {line_id}"
                    )

validate_output_rows(saved_candidate, "candidate")
validate_output_rows(saved_held, "held")
validate_output_rows(saved_excluded, "excluded")

# Candidate safety assertions.
if candidate_id_set != {
    int(row["original_line_id"]) for row in preview_rows
    if row["proposed_final_dataset_status"] == "KEEP_PREVIEW"
}:
    raise SystemExit("Candidate partition differs from preview KEEP_PREVIEW")
for row in saved_candidate:
    line_id = int(row["original_line_id"])
    if row["manual_review_status"] == "REVIEWED" and row["manual_decision"] != "KEEP":
        raise SystemExit(f"Reviewed non-KEEP row in candidate: {line_id}")
    if row["manual_review_status"] == "PENDING" and row["manual_decision"] != "UNDECIDED":
        raise SystemExit(f"Pending candidate decision altered: {line_id}")
    if line_id in human_ids:
        raise SystemExit(f"Human-review queue record in candidate: {line_id}")
    if line_id in mechanical_removal_ids:
        raise SystemExit(f"R1/R2 removal in candidate: {line_id}")
    if line_id in reviewed_remove_ids or line_id in reviewed_review_ids:
        raise SystemExit(f"REMOVE/REVIEW row in candidate: {line_id}")
    if row["inclusion_basis"] not in set(INCLUSION_BASIS.values()):
        raise SystemExit(f"Invalid candidate inclusion basis at line {line_id}")

# Held assertions.
if held_id_set != (reviewed_review_ids | human_ids):
    raise SystemExit("Held partition differs from prior REVIEW + human queue")
if len(reviewed_review_ids) != 44 or len(human_ids) != 205:
    raise SystemExit("Unexpected held source counts")
held_basis_counts = Counter(row["hold_basis"] for row in saved_held)
if held_basis_counts != {
    "PRIOR_REVIEWED_REVIEW": 44,
    "HUMAN_REVIEW_QUEUE": 205,
}:
    raise SystemExit(f"Unexpected held basis counts: {held_basis_counts}")
for row in saved_held:
    line_id = int(row["original_line_id"])
    if row["manual_review_status"] == "REVIEWED":
        if row["manual_decision"] != "REVIEW" or line_id not in reviewed_review_ids:
            raise SystemExit(f"Reviewed non-REVIEW row in held: {line_id}")
    elif row["manual_review_status"] == "PENDING":
        if line_id not in human_ids or row["manual_decision"] != "UNDECIDED":
            raise SystemExit(f"Unexpected pending held row: {line_id}")
    else:
        raise SystemExit(f"Non-candidate row in held: {line_id}")
    if line_id in mechanical_removal_ids:
        raise SystemExit(f"R1/R2 removal in held: {line_id}")
if {int(row["original_line_id"]) for row in saved_held if row["hold_basis"] == "HUMAN_REVIEW_QUEUE"} != human_ids:
    raise SystemExit("Held human-queue IDs differ from human_review_queue.csv")

# Excluded assertions.
if excluded_id_set != (reviewed_remove_ids | mechanical_removal_ids):
    raise SystemExit("Excluded partition differs from prior REMOVE + R1/R2 removals")
exclusion_basis_counts = Counter(row["exclusion_basis"] for row in saved_excluded)
if exclusion_basis_counts != {
    "PRIOR_REVIEWED_REMOVE": 93,
    "R1_EXACT_DUPLICATE_COPY": 353,
    "R2_ADDITIONAL_FORMATTING_COPY": 19,
}:
    raise SystemExit(f"Unexpected exclusion basis counts: {exclusion_basis_counts}")
for row in saved_excluded:
    line_id = int(row["original_line_id"])
    if row["manual_review_status"] == "REVIEWED":
        if row["manual_decision"] != "REMOVE" or line_id not in reviewed_remove_ids:
            raise SystemExit(f"Reviewed non-REMOVE row in excluded: {line_id}")
    elif row["manual_review_status"] == "PENDING":
        if line_id not in mechanical_removal_ids:
            raise SystemExit(f"Unauthorized pending row in excluded: {line_id}")
    else:
        raise SystemExit(f"Non-candidate row in excluded: {line_id}")
    if line_id in human_ids:
        raise SystemExit(f"Human-review queue record in excluded: {line_id}")
    if line_id in reviewed_keep_ids or line_id in reviewed_review_ids:
        raise SystemExit(f"Reviewed KEEP/REVIEW row in excluded: {line_id}")
if {int(row["original_line_id"]) for row in saved_excluded if row["exclusion_basis"] == "R1_EXACT_DUPLICATE_COPY"} != r1_ids:
    raise SystemExit("Excluded R1 IDs differ from preview R1 set")
if {int(row["original_line_id"]) for row in saved_excluded if row["exclusion_basis"] == "R2_ADDITIONAL_FORMATTING_COPY"} != r2_ids:
    raise SystemExit("Excluded R2 IDs differ from preview R2 set")

# Canonical-survivor accounting across the partitions.
candidate_canonical_ids = {
    int(row["original_line_id"]) for row in saved_candidate
    if row["canonical_survivor"] == "YES"
}
held_canonical_ids = {
    int(row["original_line_id"]) for row in saved_held
    if row["canonical_survivor"] == "YES"
}
excluded_canonical_ids = {
    int(row["original_line_id"]) for row in saved_excluded
    if row["canonical_survivor"] == "YES"
}
if (candidate_canonical_ids | held_canonical_ids | excluded_canonical_ids) != canonical_ids:
    raise SystemExit("Canonical survivor accounting differs from preview")
if excluded_canonical_ids:
    raise SystemExit("Canonical survivor appears in excluded partition")
if len(candidate_canonical_ids) != 345 or len(held_canonical_ids) != 5:
    raise SystemExit("Unexpected canonical survivor partition split")

# Final exact-pair uniqueness check on read-back candidate.
saved_duplicate_groups: dict[tuple[str, str], list[int]] = defaultdict(list)
for row in saved_candidate:
    saved_duplicate_groups[(row["english"], row["urdu"])].append(int(row["original_line_id"]))
saved_exact_duplicates = {
    tuple(sorted(ids)) for ids in saved_duplicate_groups.values() if len(ids) > 1
}
if saved_exact_duplicates != {tuple(sorted(pair)) for pair in EXPECTED_REVIEWED_DUPLICATE_PAIRS}:
    raise SystemExit(
        f"Unexpected on-disk candidate exact duplicates: {sorted(saved_exact_duplicates)}"
    )
saved_canonical_pair_counts = Counter(
    (row["english"], row["urdu"]) for row in saved_candidate
    if row["canonical_survivor"] == "YES"
)
if any(count > 1 for count in saved_canonical_pair_counts.values()):
    raise SystemExit("On-disk candidate has a repeated R1/R2 canonical exact pair")
if sum(
    row["reviewed_keep_exact_duplicate"] == "YES" for row in saved_candidate
) != 8:
    raise SystemExit("Reviewed-KEEP duplicate flags are incomplete")

# ---------------------------------------------------------------------------
# Report statistics
# ---------------------------------------------------------------------------
assert PRE_SNAPSHOT == snapshot_protected_files()
for rel_path, expected_hash in EXPECTED_INPUT_HASHES.items():
    if sha256(PROJECT_ROOT / rel_path) != expected_hash:
        raise SystemExit(f"Input changed during run: {rel_path}")

input_hash_rows = []
for rel_path, expected_hash in EXPECTED_INPUT_HASHES.items():
    actual_hash = sha256(PROJECT_ROOT / rel_path)
    input_hash_rows.append((rel_path, expected_hash, actual_hash))

output_hashes = {
    "data/processed/candidate_parallel_corpus.csv": sha256(OUTPUT_CANDIDATE_CSV),
    "data/processed/held_for_manual_review.csv": sha256(OUTPUT_HELD_CSV),
    "data/processed/excluded_records.csv": sha256(OUTPUT_EXCLUDED_CSV),
}

candidate_basis_counts = Counter(row["inclusion_basis"] for row in saved_candidate)
candidate_canonical_primary_counts = Counter(
    row["primary_assessment_category"] for row in saved_candidate
    if row["canonical_survivor"] == "YES"
)
held_canonical_list = id_list(held_canonical_ids)
prior_review_ids = sorted(reviewed_review_ids)
held_group_counts = Counter(row["hold_group"] for row in saved_held)
human_queue_counts = Counter(
    row["hold_group"] for row in saved_held if row["hold_basis"] == "HUMAN_REVIEW_QUEUE"
)
excluded_primary_counts = Counter(
    row["primary_assessment_category"] for row in saved_excluded
)
reviewed_duplicate_pairs_text = ", ".join(
    f"{a}/{b}" for a, b in EXPECTED_REVIEWED_DUPLICATE_PAIRS
)
output_hash_rows = [
    ("data/processed/candidate_parallel_corpus.csv", len(saved_candidate), len(CANDIDATE_COLUMNS), output_hashes["data/processed/candidate_parallel_corpus.csv"]),
    ("data/processed/held_for_manual_review.csv", len(saved_held), len(HELD_COLUMNS), output_hashes["data/processed/held_for_manual_review.csv"]),
    ("data/processed/excluded_records.csv", len(saved_excluded), len(EXCLUDED_COLUMNS), output_hashes["data/processed/excluded_records.csv"]),
]

generated_date = date.today().isoformat()
lines: list[str] = []
w = lines.append

w("# Phase 5 — Curated Dataset Generation Report")
w("")
w(f"- **Generated:** {generated_date} by `scripts/build_curated_dataset.py`")
w("- **Phase:** 5 — Curated Dataset Generation (reversible prepared partitions; no model training)")
w("- **Authoritative decision source:** `data/processed/manual_review.csv`")
w("- **Inputs read (unchanged):** raw English/Urdu corpus, `data/processed/manual_review.csv`, `data/processed/cleanup_preview.csv`, and `data/processed/human_review_queue.csv`.")
w("- **Outputs created:**")
w("  - `data/processed/candidate_parallel_corpus.csv` — approved and currently safe sentence pairs")
w("  - `data/processed/held_for_manual_review.csv` — 44 unresolved prior `REVIEW` records + 205 human-review queue candidates")
w("  - `data/processed/excluded_records.csv` — 93 approved `REMOVE` records + 353 R1 exact copies + 19 R2 formatting copies")
w("  - `reports/curated_dataset_report.md` — this report")
w("- **Not done:** no raw corpus file modified; `manual_review.csv` not overwritten; no translation repaired; no training dataset split created; no model trained.")
w("")

w("## 1. Executive Summary")
w("")
w("| Metric | Rows |")
w("|---|---:|")
w(f"| Original aligned corpus line IDs | {EXPECTED_RAW_COUNT:,} |")
w(f"| **Candidate parallel corpus** (`candidate_parallel_corpus.csv`) | **{len(saved_candidate):,}** |")
w(f"| **Held for manual review** (`held_for_manual_review.csv`) | **{len(saved_held):,}** |")
w(f"| **Excluded records** (`excluded_records.csv`) | **{len(saved_excluded):,}** |")
w(f"| Accounted-for total (disjoint union) | **{len(saved_candidate) + len(saved_held) + len(saved_excluded):,}** |")
w("")
w(f"Partition equation: **{len(saved_candidate):,} candidate + {len(saved_held):,} held + {len(saved_excluded):,} excluded = {EXPECTED_RAW_COUNT:,} original IDs**. Every ID appears in exactly one partition with its exact original English and Urdu text.")
w("")

w("## 2. Partition Accounting")
w("")
w("| Partition | Rows | Derivation from `cleanup_preview.csv` |")
w("|---|---:|---|")
w(f"| `candidate_parallel_corpus.csv` | {len(saved_candidate):,} | `KEEP_PREVIEW` |")
w(f"| `held_for_manual_review.csv` | {len(saved_held):,} | `HOLD_PREVIEW` |")
w(f"| `excluded_records.csv` | {len(saved_excluded):,} | `REMOVE_PREVIEW` |")
w(f"| **Total** | **{EXPECTED_RAW_COUNT:,}** | All original line IDs accounted for once |")
w("")

w("## 3. Candidate Parallel Corpus")
w("")
w("`candidate_parallel_corpus.csv` contains only approved or currently safe pairs. It includes unflagged non-candidates, finalized reviewed `KEEP` rows, and pending rows that survived R1/R2 and are not in the human-review queue.")
w("")
w("| Inclusion basis | Preview action | Rows |")
w("|---|---|---:|")
for basis, action in [
    ("UNFLAGGED_NON_CANDIDATE", "KEEP_UNFLAGGED"),
    ("REVIEWED_KEEP", "KEEP_PREVIOUSLY_REVIEWED_KEEP"),
    ("SAFE_PENDING_SURVIVOR", "KEEP_PROPOSED_SAFE"),
]:
    w(f"| `{basis}` | `{action}` | {candidate_basis_counts[basis]:,} |")
w(f"| **Total candidate corpus** | | **{len(saved_candidate):,}** |")
w("")
w(f"- **Safe pending rows:** {candidate_basis_counts['SAFE_PENDING_SURVIVOR']:,} = 2,518 valid translation variations + {candidate_canonical_primary_counts['EXACT_DUPLICATE_PAIR']} R1 exact-pair canonicals + {candidate_canonical_primary_counts['MINOR_FORMATTING_PROBLEM']} R2 formatting canonicals.")
w(f"- **Canonical survivors in candidate:** {len(candidate_canonical_ids)} of the 350 combined canonical survivors ({candidate_canonical_primary_counts['EXACT_DUPLICATE_PAIR']} exact-primary + {candidate_canonical_primary_counts['MINOR_FORMATTING_PROBLEM']} formatting-primary).")
w(f"- **Canonical survivors held, not in candidate:** {held_canonical_list} (3 semantic-held canonicals + 2 context-held canonicals).")
w("- **No unresolved `REVIEW` rows, no `REMOVE` rows, and no human-review queue records are in the candidate corpus.**")
w("")
w("### Reviewed-KEEP exact-pair exception")
w("")
w(f"Exact-pair uniqueness audit: R1/R2 canonical survivors are unique (0 repeated canonical pairs). However, the candidate corpus contains **4 pre-existing exact pairs (8 rows)** whose two members are both finalized `REVIEWED/KEEP` rows in `manual_review.csv`: **{reviewed_duplicate_pairs_text}**. Human review explicitly accepted both members of each pair; they are retained because `manual_review.csv` is authoritative and `REVIEWED/KEEP` must be included. They are not R1/R2 canonical survivors and are flagged `reviewed_keep_exact_duplicate=YES` with their peer ID in `reviewed_keep_duplicate_peer_ids`. If strict pair-level uniqueness is required before training, these 8 rows require a separate human decision; they were not silently removed or re-decided here.")
w("")

w("## 4. Held for Manual Review")
w("")
w("`held_for_manual_review.csv` contains every unresolved record, split into the 44 previously finalized `REVIEW` rows and the 205 unique human-review queue candidates from Phase 3/4. No record is repaired or re-labeled.")
w("")
w("| Hold basis | Rows | Meaning |")
w("|---|---:|---|")
w(f"| `PRIOR_REVIEWED_REVIEW` | {held_basis_counts['PRIOR_REVIEWED_REVIEW']} | Finalized manual decision `REVIEW`; remains held without change. |")
w(f"| `HUMAN_REVIEW_QUEUE` | {held_basis_counts['HUMAN_REVIEW_QUEUE']} | Unique unresolved Phase 3/4 human-review queue candidates, grouped into five categories. |")
w(f"| **Total held** | **{len(saved_held)}** | |")
w("")
w("### Human-review queue groups within held file")
w("")
w("| Priority | Hold group | Rows |")
w("|---:|---|---:|")
for index, group in enumerate(REVIEW_GROUP_ORDER, 1):
    w(f"| {index} | `{group}` | {human_queue_counts[group]} |")
w(f"| | **Human queue subtotal** | **{sum(human_queue_counts.values())}** |")
w("")
w("- The two Q4/Q5 overlap rows (`9279`, `14616`) remain unique in `CONTEXT_DEPENDENT_TRANSLATIONS` and retain `also_in_duplicate_variation_queue=YES`.")
w(f"- **Prior `REVIEW` IDs (44):** {id_list(prior_review_ids)}")
w(f"- **Held canonical survivors (5):** {held_canonical_list} — these stay out of the candidate corpus pending resolution.")
w("")

w("## 5. Excluded Records")
w("")
w("`excluded_records.csv` contains every approved removal and every redundant duplicate copy. No excluded row is deleted from the original corpus or from the preview files; exclusion is recorded as a partition assignment.")
w("")
w("| Exclusion basis | Rule | Rows | Meaning |")
w("|---|---|---:|---|")
rule_meaning = {
    "PRIOR_REVIEWED_REMOVE": "Approved finalized `REMOVE` decision from `manual_review.csv`.",
    "R1_EXACT_DUPLICATE_COPY": "Redundant exact-duplicate copy removed in favor of a lower-ID canonical survivor.",
    "R2_ADDITIONAL_FORMATTING_COPY": "Additional strict punctuation/orthography variant removed after R1.",
}
for basis, rule in [
    ("PRIOR_REVIEWED_REMOVE", "REVIEWED_REMOVE"),
    ("R1_EXACT_DUPLICATE_COPY", "R1"),
    ("R2_ADDITIONAL_FORMATTING_COPY", "R2"),
]:
    w(f"| `{basis}` | `{rule}` | {exclusion_basis_counts[basis]} | {rule_meaning[basis]} |")
w(f"| **Total excluded** | | **{len(saved_excluded)}** | |")
w("")
w("| Excluded primary assessment category | Rows |")
w("|---|---:|")
for category, count in excluded_primary_counts.most_common():
    w(f"| `{category}` | {count} |")
w(f"| **Total** | **{len(saved_excluded)}** |")
w("")
w("- R1 removes 353 exact copies; R2 adds 19 unique formatting removals after R1; the two sets are disjoint (353 + 19 = 372).")
w("- Two exact-pair R1 canonicals are superseded by lower-ID formatting canonicals under R2: `5445 → 2699` (`FORMAT_002`) and `17836 → 4819` (`FORMAT_005`).")
w("- Preserved canonical targets are recorded in `proposed_canonical_line_id`; no excluded row is also a canonical survivor.")
w("")

w("## 6. Validation Results")
w("")
w("| # | Required validation | Result | Evidence |")
w("|---:|---|---|---|")
w(f"| 1 | Every original line ID accounted for | **PASS** | Candidate {len(saved_candidate):,} + held {len(saved_held)} + excluded {len(saved_excluded)} = {EXPECTED_RAW_COUNT:,}; partition ID sets are pairwise disjoint and their union is exactly 1..24,525. |")
w(f"| 2 | No English–Urdu alignment errors | **PASS** | Every row in all three CSVs matches the raw English and Urdu line at index `original_line_id - 1`; all manual-candidate source text matches raw text. |")
w(f"| 3 | No repeated canonical exact pairs | **PASS with documented manual-review exception** | Zero repeated exact pairs among R1/R2 canonical survivors (345 in candidate, all unique; 350 total canonical survivors unique). Four pre-existing exact pairs (8 rows: {reviewed_duplicate_pairs_text}) are finalized `REVIEWED/KEEP` pairs retained because `manual_review.csv` is authoritative; they are flagged `reviewed_keep_exact_duplicate=YES` and are not R1/R2 canonicals. See exception note in Section 3. |")
w(f"| 4 | No unresolved REVIEW records in candidate | **PASS** | All 44 prior `REVIEWED/REVIEW` rows are in `held_for_manual_review.csv`; all 205 human-queue rows are held; candidate contains 0 rows with manual decision `REVIEW` or human-review membership. |")
w(f"| 5 | No REMOVE records in candidate | **PASS** | All 93 finalized `REVIEWED/REMOVE` rows are in `excluded_records.csv`; candidate contains 0 rows with manual decision `REMOVE`. |")
w(f"| 6 | No human-review queue records in candidate | **PASS** | All 205 unique queue IDs are in `held_for_manual_review.csv`; `candidate ∩ human_review_queue = 0` IDs. |")
w(f"| 7 | Preserve original line IDs | **PASS** | No ID was renumbered or dropped; original IDs are retained in all outputs and in `original_line_id`; R1/R2 target canonical IDs are also preserved in `proposed_canonical_line_id`. |")
w(f"| 8 | Verify raw files using SHA-256 | **PASS** | Both raw corpus SHA-256 hashes match their recorded expected values before and after generation; all 5 source input hashes matched before/after; snapshot of {len(PRE_SNAPSHOT)} protected existing project files matched exactly. See Section 7. |")
w("")

w("## 7. SHA-256 Input Verification")
w("")
w("| File | Expected SHA-256 | Actual SHA-256 (before and after) | Status |")
w("|---|---|---|---|")
for rel_path, expected_hash, actual_hash in input_hash_rows:
    w(f"| `{rel_path}` | `{expected_hash}` | `{actual_hash}` | **MATCH** |")
w("")
w(f"Raw corpus files verified: `english-corpus.txt` and `urdu-corpus.txt` each remain at 24,525 lines with unchanged SHA-256. A before/after snapshot of all {len(PRE_SNAPSHOT)} other protected project files (excluding the four Phase 5 outputs) also matched exactly; no existing file was modified.")
w("")

w("## 8. Output Files")
w("")
w("| File | Rows | Columns | SHA-256 | Purpose |")
w("|---|---:|---:|---|---|")
purpose = {
    "data/processed/candidate_parallel_corpus.csv": "Approved and currently safe sentence pairs ready for a later, separately approved split stage.",
    "data/processed/held_for_manual_review.csv": "Unresolved prior REVIEW rows plus the 205 human-review queue candidates.",
    "data/processed/excluded_records.csv": "Approved REMOVE rows plus R1 exact copies and R2 formatting copies.",
}
for rel_path, row_count, column_count, file_hash in output_hash_rows:
    w(f"| `{rel_path}` | {row_count:,} | {column_count} | `{file_hash}` | {purpose[rel_path]} |")
w("| `reports/curated_dataset_report.md` | — | — | — | This validation report. |")
w("")

w("## 9. Reversibility and Next-Stage Constraints")
w("")
w("- **Reversible:** every original line ID appears in exactly one output partition with exact original text, and all source files remain byte-for-byte unchanged; the original corpus can be reconstructed from the partition outputs or retained sources.")
w("- **Manual decisions authoritative:** `manual_review.csv` remains unchanged with KEEP 100 / REMOVE 93 / REVIEW 44 and 3,440 PENDING records.")
w("- **No translation repairs:** all English and Urdu strings are exact copies of the raw corpus; no normalization or correction was written.")
w("- **No training yet:** no train/validation/test split was created and no model training, tokenization, vocabulary building, or dataset serialization for training was started.")
w("- **Open exception:** the four reviewed-KEEP exact pairs documented in Section 3 remain in the candidate corpus because overriding them would conflict with the authoritative `KEEP` decisions; resolve them in a later human decision if strict pair-level uniqueness before training is required.")
w("")

report_text = "\n".join(lines) + "\n"
OUTPUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT_REPORT.write_text(report_text, encoding="utf-8")

# ---------------------------------------------------------------------------
# Post-write integrity and artifact validation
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

report_saved = OUTPUT_REPORT.read_text(encoding="utf-8")
for token in [
    "Every original line ID accounted for",
    "PASS with documented manual-review exception",
    "23,811",
    "249",
    "465",
    "24,525",
    "205",
    "353",
    "19",
    "372",
    reviewed_duplicate_pairs_text,
    "No training yet",
]:
    if token not in report_saved:
        raise SystemExit(f"Validation report missing expected content: {token}")

# Final on-disk checks after report generation.
final_candidate = read_csv(OUTPUT_CANDIDATE_CSV)[1]
final_held = read_csv(OUTPUT_HELD_CSV)[1]
final_excluded = read_csv(OUTPUT_EXCLUDED_CSV)[1]
assert len(final_candidate) == 23811
assert len(final_held) == 249
assert len(final_excluded) == 465
all_final_ids = [
    int(row["original_line_id"])
    for rows in (final_candidate, final_held, final_excluded)
    for row in rows
]
assert len(all_final_ids) == 24525
assert sorted(all_final_ids) == list(range(1, 24526))

print("Phase 5 curated dataset generation complete (reversible preparation)")
print(f"  Original line IDs accounted for: {len(all_final_ids):,} (disjoint union of three partitions)")
print(f"  candidate_parallel_corpus.csv: {len(final_candidate):,} rows")
print(f"    unflagged=20,848; reviewed_keep=100; safe_pending={candidate_basis_counts['SAFE_PENDING_SURVIVOR']:,}")
print(f"    canonical survivors in candidate: {len(candidate_canonical_ids)} (331 exact-primary + 14 formatting-primary)")
print(f"  held_for_manual_review.csv: {len(final_held):,} rows")
print(f"    prior_review=44; human_review_queue=205")
print(f"    queue groups: " + "; ".join(f"{g}={human_queue_counts[g]}" for g in REVIEW_GROUP_ORDER))
print(f"  excluded_records.csv: {len(final_excluded):,} rows")
print(f"    prior_remove=93; R1={len(r1_ids)}; R2={len(r2_ids)}")
print(f"  Validation checks: 1-8 accounted for; check 3 has 4 documented reviewed-KEEP exact-pair exceptions")
print(f"    exception pairs: {reviewed_duplicate_pairs_text}")
print(f"  Raw corpus SHA-256 verified: english={sha256(RAW_EN_PATH)}")
print(f"                               urdu   ={sha256(RAW_UR_PATH)}")
print(f"  Protected existing files verified unchanged: {len(POST_SNAPSHOT)}")
print(f"  Outputs created:")
print(f"    {OUTPUT_CANDIDATE_CSV.relative_to(PROJECT_ROOT)}")
print(f"    {OUTPUT_HELD_CSV.relative_to(PROJECT_ROOT)}")
print(f"    {OUTPUT_EXCLUDED_CSV.relative_to(PROJECT_ROOT)}")
print(f"    {OUTPUT_REPORT.relative_to(PROJECT_ROOT)}")
