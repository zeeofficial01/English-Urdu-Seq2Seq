#!/usr/bin/env python3
"""Phase 4 dry-run: prepare the final cleaning preview and human-review queue.

Inputs (read only):
  - data/processed/manual_review.csv
  - data/processed/duplicate_review_priority.csv
  - data/processed/duplicate_review_deferred.csv
  - data/processed/final_pending_review_summary.csv (Phase 3 assessment)
  - data/raw/english-urdu-corpus/english-corpus.txt
  - data/raw/english-urdu-corpus/urdu-corpus.txt

New outputs created by this script:
  - data/processed/cleanup_preview.csv
  - data/processed/human_review_queue.csv
  - reports/final_cleanup_preview.md

Dry-run only: nothing is deleted, repaired, normalized in the source files,
reordered, or used to create a training dataset. Existing files must remain
byte-for-byte unchanged.
"""

from __future__ import annotations

import csv
import hashlib
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "english-urdu-corpus"
REPORTS_DIR = PROJECT_ROOT / "reports"

MANUAL_REVIEW_CSV = DATA_PROCESSED / "manual_review.csv"
PRIORITY_CSV = DATA_PROCESSED / "duplicate_review_priority.csv"
DEFERRED_CSV = DATA_PROCESSED / "duplicate_review_deferred.csv"
ASSESSMENT_CSV = DATA_PROCESSED / "final_pending_review_summary.csv"
RAW_EN_PATH = RAW_DIR / "english-corpus.txt"
RAW_UR_PATH = RAW_DIR / "urdu-corpus.txt"

OUTPUT_PREVIEW_CSV = DATA_PROCESSED / "cleanup_preview.csv"
OUTPUT_QUEUE_CSV = DATA_PROCESSED / "human_review_queue.csv"
OUTPUT_REPORT = REPORTS_DIR / "final_cleanup_preview.md"

EXPECTED_CORE_HASHES = {
    "data/processed/manual_review.csv": "7022a1b2d9624b70de2e6b4c4ecd3d3aaed7bde9c9920daeff079432e6a2229f",
    "data/processed/duplicate_review_priority.csv": "7df267a12fe830b5908a38f2bea7e518a90db5f6d486e07b18b8d7280677b35b",
    "data/processed/duplicate_review_deferred.csv": "22ace694827ea800032cca9247a19d82b1f18c1d6e31c53f464b2aab46bd04b1",
    "data/processed/final_pending_review_summary.csv": "0ac185faf3b6b90418ef7a8b4b8a7790e8b3b62746e0131608502d6dcdc60253",
    "data/raw/english-urdu-corpus/english-corpus.txt": "f26112d13df029aff85c983fd3b3c844fdfa5631ce5ec448b84b654cdb55d439",
    "data/raw/english-urdu-corpus/urdu-corpus.txt": "fae76904bb6299fb72316b6bccb2f291daa06cd8a4b4599f4dfcceabeecb2da1",
}

URDU_TRANSLATION = str.maketrans({
    "ي": "ی",
    "ى": "ی",
    "ك": "ک",
    "ة": "ہ",
    "ۀ": "ہ",
    "ۃ": "ہ",
    "ه": "ہ",
    "ؤ": "و",
    "ئ": "ی",
    "أ": "ا",
    "إ": "ا",
    "ٱ": "ا",
    "آ": "ا",
})

REVIEW_GROUP_ORDER = [
    "CLEAR_DEFECTS",
    "SEMANTIC_MISMATCHES",
    "MIXED_SCRIPT_ISSUES",
    "CONTEXT_DEPENDENT_TRANSLATIONS",
    "REMAINING_DUPLICATE_TRANSLATION_VARIATIONS",
]

REVIEW_GROUP_PRIORITY = {name: index + 1 for index, name in enumerate(REVIEW_GROUP_ORDER)}

REVIEW_GROUP_FOCUS = {
    "CLEAR_DEFECTS": "Confirm REMOVE: HIGH-severity clear semantic mismatch.",
    "SEMANTIC_MISMATCHES": "Bilingual semantic review; decide KEEP, REMOVE, or REVIEW.",
    "MIXED_SCRIPT_ISSUES": "Bilingual review of Latin-script token(s) in Urdu; do not auto-normalize.",
    "CONTEXT_DEPENDENT_TRANSLATIONS": "Check pending English against shared Urdu and reviewed context; do not inherit context decisions blindly.",
    "REMAINING_DUPLICATE_TRANSLATION_VARIATIONS": "Decide whether the alternative Urdu translation is valid, duplicate, or defective.",
}

SOURCE_QUEUE_TO_GROUP = {
    "Q1_CLEAR_DEFECT_CONFIRM": "CLEAR_DEFECTS",
    "Q2_SEMANTIC_MISMATCH": "SEMANTIC_MISMATCHES",
    "Q3_MIXED_SCRIPT": "MIXED_SCRIPT_ISSUES",
    "Q4_CONTEXT_LINKED": "CONTEXT_DEPENDENT_TRANSLATIONS",
    "Q5_BATCH03_VARIATION_CHOICE": "REMAINING_DUPLICATE_TRANSLATION_VARIATIONS",
}

PREVIEW_COLUMNS = [
    "original_line_id",
    "english",
    "urdu",
    "source_group",
    "manual_review_status",
    "existing_decision",
    "existing_reviewer_notes",
    "issue_categories",
    "severity",
    "primary_assessment_category",
    "proposed_action",
    "proposed_final_dataset_status",
    "mechanical_rule",
    "r1_proposed_removal",
    "r2_additional_proposed_removal",
    "canonical_survivor",
    "proposed_canonical_line_id",
    "exact_pair_group_id",
    "exact_pair_role",
    "formatting_group_id",
    "formatting_group_type",
    "formatting_role_after_r1",
    "human_review_required",
    "human_review_group",
    "human_review_queues_source",
    "rationale",
]

QUEUE_COLUMNS = [
    "queue_item_id",
    "queue_order",
    "review_group",
    "review_group_priority",
    "review_focus",
    "original_line_id",
    "english",
    "urdu",
    "review_status",
    "decision",
    "reviewer_notes",
    "issue_categories",
    "severity",
    "assessment_primary_category",
    "suggested_disposition",
    "human_review_queues_source",
    "also_in_duplicate_variation_queue",
    "context_risk_level",
    "context_reviewed_ids",
    "context_reviewed_decisions",
    "context_review_note",
    "human_review_rationale",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def normalize_urdu(text: str) -> str:
    value = unicodedata.normalize("NFC", text)
    value = value.translate(URDU_TRANSLATION)
    value = re.sub(r"[\u064B-\u065F\u0670\u0640]", "", value)
    value = re.sub(r"[\u200c\u200d\u200e\u200f]", "", value)
    value = re.sub(r"[۔؟،؛]", " ", value)
    value = re.sub(r"[^\u0600-\u06FF0-9\s]", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def normalize_english(text: str) -> str:
    value = unicodedata.normalize("NFKC", text).lower()
    value = value.replace("’", "'").replace("‘", "'")
    value = re.sub(r"[^a-z0-9\s]", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def md_escape(value) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ").strip()


def id_list(ids) -> str:
    return ", ".join(str(i) for i in sorted((int(x) for x in ids)))


def snapshot_protected_files() -> dict[str, str]:
    excluded = {
        OUTPUT_PREVIEW_CSV.relative_to(PROJECT_ROOT).as_posix(),
        OUTPUT_QUEUE_CSV.relative_to(PROJECT_ROOT).as_posix(),
        OUTPUT_REPORT.relative_to(PROJECT_ROOT).as_posix(),
    }
    skip_dirs = {".venv", "outputs", "__pycache__", ".git"}
    protected = {}
    for path in PROJECT_ROOT.rglob("*"):
        rel = path.relative_to(PROJECT_ROOT)
        if not path.is_file() or rel.as_posix() in excluded:
            continue
        if any(part in skip_dirs for part in rel.parts):
            continue
        protected[rel.as_posix()] = sha256(path)
    return protected


# ---------------------------------------------------------------------------
# Load and verify immutable inputs
# ---------------------------------------------------------------------------
PRE_SNAPSHOT = snapshot_protected_files()
for rel_path, expected in EXPECTED_CORE_HASHES.items():
    actual = sha256(PROJECT_ROOT / rel_path)
    if actual != expected:
        raise SystemExit(f"Input integrity failure: {rel_path}: {actual} != {expected}")

manual_rows = read_csv(MANUAL_REVIEW_CSV)
manual_by_id = {int(row["original_line_id"]): row for row in manual_rows}
manual_ids = [int(row["original_line_id"]) for row in manual_rows]
if len(manual_rows) != 3677 or manual_ids != sorted(manual_ids) or len(set(manual_ids)) != 3677:
    raise SystemExit("manual_review.csv must have 3,677 unique ascending IDs")

raw_english = RAW_EN_PATH.read_text(encoding="utf-8").splitlines()
raw_urdu = RAW_UR_PATH.read_text(encoding="utf-8").splitlines()
raw_count = len(raw_english)
if raw_count != 24525 or len(raw_urdu) != 24525:
    raise SystemExit("Raw corpora must each have 24,525 lines")
for line_id, row in manual_by_id.items():
    if row["english"] != raw_english[line_id - 1] or row["urdu"] != raw_urdu[line_id - 1]:
        raise SystemExit(f"Manual candidate text differs from raw corpus at line {line_id}")

pending_rows = [row for row in manual_rows if row["review_status"] == "PENDING"]
reviewed_rows = [row for row in manual_rows if row["review_status"] == "REVIEWED"]
pending_by_id = {int(row["original_line_id"]): row for row in pending_rows}
reviewed_by_id = {int(row["original_line_id"]): row for row in reviewed_rows}
if len(pending_rows) != 3440 or len(reviewed_rows) != 237:
    raise SystemExit("Expected 3,440 PENDING and 237 REVIEWED manual rows")
if any(row["decision"] != "UNDECIDED" for row in pending_rows):
    raise SystemExit("Every PENDING row must remain UNDECIDED")

# Read the two named prior duplicate-review decision files and verify that
# they only reference already-reviewed rows and exact original text.
priority_rows = read_csv(PRIORITY_CSV)
deferred_rows = read_csv(DEFERRED_CSV)
if len(priority_rows) != 63 or len({r["original_line_id"] for r in priority_rows}) != 63:
    raise SystemExit("duplicate_review_priority.csv must have 63 unique rows")
if len(deferred_rows) != 34 or len({r["original_line_id"] for r in deferred_rows}) != 34:
    raise SystemExit("duplicate_review_deferred.csv must have 34 unique rows")
for label, rows in (("priority", priority_rows), ("deferred", deferred_rows)):
    for row in rows:
        line_id = int(row["original_line_id"])
        if line_id not in reviewed_by_id:
            raise SystemExit(f"{label} row {line_id} is not REVIEWED in manual_review.csv")
        if row["english"] != raw_english[line_id - 1] or row["urdu"] != raw_urdu[line_id - 1]:
            raise SystemExit(f"{label} row {line_id} text does not match raw corpus")
priority_decision_matches = sum(
    row["triage_decision"] == reviewed_by_id[int(row["original_line_id"])]["decision"]
    for row in priority_rows
)
deferred_decision_matches = sum(
    row["reviewer_decision"] == reviewed_by_id[int(row["original_line_id"])]["decision"]
    for row in deferred_rows
)
if priority_decision_matches != 61 or deferred_decision_matches != 29:
    raise SystemExit("Unexpected placeholder differences in priority/deferred decision columns")

# Phase 3 assessment summary must align one-to-one with pending rows.
assessment_rows = read_csv(ASSESSMENT_CSV)
assessment_by_id = {int(row["original_line_id"]): row for row in assessment_rows}
if len(assessment_rows) != 3440 or [int(r["original_line_id"]) for r in assessment_rows] != [
    int(r["original_line_id"]) for r in pending_rows
]:
    raise SystemExit("Assessment summary must align one-to-one with pending rows in manual order")
for row in assessment_rows:
    line_id = int(row["original_line_id"])
    manual_row = pending_by_id[line_id]
    for field in ("english", "urdu", "issue_categories", "severity", "review_status", "decision"):
        if row[field] != manual_row[field]:
            raise SystemExit(f"Assessment field mismatch at line {line_id}: {field}")

# ---------------------------------------------------------------------------
# R1: exact duplicate English-Urdu pairs among PENDING rows
# ---------------------------------------------------------------------------
exact_groups_map = defaultdict(list)
for row in pending_rows:
    exact_groups_map[(row["english"], row["urdu"])].append(row)
exact_groups = sorted(
    ((key, rows) for key, rows in exact_groups_map.items() if len(rows) > 1),
    key=lambda item: min(int(r["original_line_id"]) for r in item[1]),
)
r1_canonical_ids: set[int] = set()
r1_removal_ids: set[int] = set()
exact_info: dict[int, dict] = {}
exact_groups_out = []
for index, ((english, urdu), rows) in enumerate(exact_groups, 1):
    group_id = f"EXACT_{index:03d}"
    ordered = sorted(rows, key=lambda r: int(r["original_line_id"]))
    canonical_id = int(ordered[0]["original_line_id"])
    ids = [int(r["original_line_id"]) for r in ordered]
    r1_canonical_ids.add(canonical_id)
    for row in ordered:
        line_id = int(row["original_line_id"])
        role = "CANONICAL_LOWEST_ID" if line_id == canonical_id else "REDUNDANT_COPY"
        if role == "REDUNDANT_COPY":
            r1_removal_ids.add(line_id)
        exact_info[line_id] = {
            "group_id": group_id,
            "role": role,
            "canonical_id": canonical_id,
            "group_ids": ids,
        }
    exact_groups_out.append({
        "group_id": group_id,
        "english": english,
        "urdu": urdu,
        "canonical_id": canonical_id,
        "ids": ids,
    })

if len(exact_groups_out) != 337 or len(exact_info) != 690:
    raise SystemExit("R1 must identify 337 groups / 690 exact-pair rows")
if len(r1_canonical_ids) != 337 or len(r1_removal_ids) != 353:
    raise SystemExit("R1 must retain 337 canonicals and mark 353 redundant copies for removal")
if set(exact_info) != {i for i in pending_by_id if "EXACT_DUPLICATE_PAIR" in assessment_by_id[i]["issue_categories"]}:
    raise SystemExit("R1 groups do not match PENDING EXACT_DUPLICATE_PAIR flags")

# Cross-check R1 removals against the Phase 3 assessment recommendations.
assessment_r1_removals = {
    int(row["original_line_id"])
    for row in assessment_rows
    if row["automated_rule_recommendation"] == "R1:REMOVE_DUPLICATE_COPY"
}
if assessment_r1_removals != r1_removal_ids:
    raise SystemExit("R1 removal set differs from Phase 3 assessment R1 recommendations")

# ---------------------------------------------------------------------------
# R2: strict minor formatting duplicates AFTER R1 (never valid alternatives)
# ---------------------------------------------------------------------------
# Build strict normalized formatting groups on pending rows. A group requires
# either identical raw English plus equal normalized Urdu, or identical raw
# Urdu plus equal normalized English. Different translations are never grouped.
by_english_all = defaultdict(list)
by_urdu_pending = defaultdict(list)
for row in manual_rows:
    by_english_all[row["english"]].append(row)
for row in pending_rows:
    by_urdu_pending[row["urdu"]].append(row)

formatting_groups = []
for english, rows in by_english_all.items():
    pending_group = [row for row in rows if row["review_status"] == "PENDING"]
    if (
        len(pending_group) >= 2
        and len({row["urdu"] for row in pending_group}) > 1
        and len({normalize_urdu(row["urdu"]) for row in pending_group}) == 1
    ):
        formatting_groups.append(("URDU_FORMAT_ORTHO_VARIANT", english, pending_group))
for urdu, rows in by_urdu_pending.items():
    if (
        len(rows) >= 2
        and len({row["english"] for row in rows}) > 1
        and len({normalize_english(row["english"]) for row in rows}) == 1
    ):
        formatting_groups.append(("ENGLISH_FORMAT_VARIANT", urdu, rows))

formatting_groups.sort(key=lambda item: min(int(r["original_line_id"]) for r in item[2]))
formatting_info: dict[int, dict] = {}
formatting_groups_out = []
for index, (group_type, group_key, rows) in enumerate(formatting_groups, 1):
    group_id = f"FORMAT_{index:03d}"
    ordered = sorted(rows, key=lambda r: int(r["original_line_id"]))
    ids = [int(r["original_line_id"]) for r in ordered]
    for row in ordered:
        formatting_info[int(row["original_line_id"])] = {
            "group_id": group_id,
            "group_type": group_type,
            "group_key": group_key,
            "group_ids": ids,
        }
    formatting_groups_out.append({
        "group_id": group_id,
        "group_type": group_type,
        "group_key": group_key,
        "ids": ids,
    })

if len(formatting_groups_out) != 19 or len(formatting_info) != 44:
    raise SystemExit("Strict formatting detection must find 19 groups / 44 rows")

# Apply R1 first; then consolidate remaining rows in each strict formatting
# group to the lowest surviving original_line_id.
r2_removal_ids: set[int] = set()
r2_groups_applied = []
formatting_after_r1_role: dict[int, str] = {}
formatting_after_r1_canonical: dict[int, int] = {}
for group in formatting_groups_out:
    if not any(i in formatting_info for i in group["ids"]):
        continue
    survivors = [i for i in group["ids"] if i not in r1_removal_ids]
    if len(survivors) < 2:
        for line_id in group["ids"]:
            formatting_after_r1_role[line_id] = (
                "EXCLUDED_BY_R1_BEFORE_R2" if line_id in r1_removal_ids else "SINGLE_SURVIVOR_NO_R2"
            )
        continue
    canonical_id = min(survivors)
    added_here = []
    for line_id in group["ids"]:
        if line_id in r1_removal_ids:
            formatting_after_r1_role[line_id] = "EXCLUDED_BY_R1_BEFORE_R2"
        elif line_id == canonical_id:
            formatting_after_r1_role[line_id] = "CANONICAL_LOWEST_SURVIVOR"
            formatting_after_r1_canonical[line_id] = canonical_id
        else:
            formatting_after_r1_role[line_id] = "R2_REMOVE_VARIANT"
            formatting_after_r1_canonical[line_id] = canonical_id
            r2_removal_ids.add(line_id)
            added_here.append(line_id)
    r2_groups_applied.append({
        "group_id": group["group_id"],
        "group_type": group["group_type"],
        "group_key": group["group_key"],
        "canonical_id": canonical_id,
        "removed_ids": sorted(added_here),
        "r1_overlap_ids": sorted(i for i in group["ids"] if i in r1_removal_ids),
    })

if len(r2_removal_ids) != 19 or len(r2_groups_applied) != 19:
    raise SystemExit("R2 must add exactly 19 unique removals across 19 groups after R1")
if r1_removal_ids & r2_removal_ids:
    raise SystemExit("R1 and R2 removals must be disjoint")

assessment_r2_removals = {
    int(row["original_line_id"])
    for row in assessment_rows
    if row["automated_rule_recommendation"] in {
        "R2:REMOVE_VARIANT_COPY",
        "R2:REMOVE_VARIANT_COPY_REPLACES_R1_CANONICAL",
    }
}
if assessment_r2_removals != r2_removal_ids:
    raise SystemExit("R2 removal set differs from Phase 3 assessment R2 recommendations")

r1_r2_removal_ids = r1_removal_ids | r2_removal_ids
if len(r1_r2_removal_ids) != 372:
    raise SystemExit("Combined R1+R2 unique removals must equal 372")

# Combined canonical survivors: 337 exact canonicals minus 2 superseded by R2,
# plus 15 formatting-primary canonicals that were not already exact canonicals.
combined_canonical_ids = (r1_canonical_ids - r2_removal_ids) | {
    group["canonical_id"] for group in r2_groups_applied
}
if len(combined_canonical_ids) != 350:
    raise SystemExit("Combined canonical survivor set must contain 350 rows")

canonical_primary_counts = Counter(
    assessment_by_id[i]["primary_assessment_category"] for i in combined_canonical_ids
)
if canonical_primary_counts != {
    "EXACT_DUPLICATE_PAIR": 332,
    "MINOR_FORMATTING_PROBLEM": 15,
    "POSSIBLE_SEMANTIC_MISMATCH": 3,
}:
    raise SystemExit(f"Unexpected canonical survivor breakdown: {canonical_primary_counts}")
if r1_r2_removal_ids & combined_canonical_ids:
    raise SystemExit("A proposed removal cannot also be a canonical survivor")

# ---------------------------------------------------------------------------
# Human-review queue: 205 unique rows from the Phase 3 assessment
# ---------------------------------------------------------------------------
source_queue_members: dict[str, set[int]] = defaultdict(set)
human_ids: set[int] = set()
for row in assessment_rows:
    line_id = int(row["original_line_id"])
    if row["human_review_required"] == "YES":
        human_ids.add(line_id)
        queues = [q for q in row["human_review_queues"].split(";") if q]
        if not queues:
            raise SystemExit(f"Human-required row {line_id} has no queue token")
        for queue in queues:
            if queue not in SOURCE_QUEUE_TO_GROUP:
                raise SystemExit(f"Unknown assessment queue {queue} at line {line_id}")
            source_queue_members[queue].add(line_id)
    elif row["human_review_queues"]:
        raise SystemExit(f"Non-human row {line_id} unexpectedly has queue tokens")

if len(human_ids) != 205:
    raise SystemExit("Phase 3 human-review ID set must contain 205 unique rows")
if human_ids & r1_r2_removal_ids:
    raise SystemExit("A human-review row cannot also be a mechanical removal")
if human_ids & set(reviewed_by_id):
    raise SystemExit("A human-review row cannot be a previously reviewed row")

expected_source_counts = {
    "Q1_CLEAR_DEFECT_CONFIRM": 3,
    "Q2_SEMANTIC_MISMATCH": 55,
    "Q3_MIXED_SCRIPT": 22,
    "Q4_CONTEXT_LINKED": 29,
    "Q5_BATCH03_VARIATION_CHOICE": 98,
}
if {name: len(ids) for name, ids in source_queue_members.items()} != expected_source_counts:
    raise SystemExit("Unexpected Phase 3 source queue counts")
if source_queue_members["Q4_CONTEXT_LINKED"] & source_queue_members["Q5_BATCH03_VARIATION_CHOICE"] != {9279, 14616}:
    raise SystemExit("Unexpected Q4/Q5 overlap")

# Assign each unique human row to exactly one queue group. Precedence follows
# the requested order: defects, semantic, mixed-script, context, remaining
# duplicate variation. The 2 Q4/Q5 overlap rows go to context and retain their
# source-queue annotation in the output CSV.
assigned_human_group: dict[int, str] = {}
for line_id in human_ids:
    row = assessment_by_id[line_id]
    queues = {q for q in row["human_review_queues"].split(";") if q}
    selected = None
    for queue in (
        "Q1_CLEAR_DEFECT_CONFIRM",
        "Q2_SEMANTIC_MISMATCH",
        "Q3_MIXED_SCRIPT",
        "Q4_CONTEXT_LINKED",
        "Q5_BATCH03_VARIATION_CHOICE",
    ):
        if queue in queues:
            selected = SOURCE_QUEUE_TO_GROUP[queue]
            break
    if selected is None:
        raise SystemExit(f"Could not assign human group for line {line_id}")
    assigned_human_group[line_id] = selected

human_group_counts = Counter(assigned_human_group.values())
if human_group_counts != {
    "CLEAR_DEFECTS": 3,
    "SEMANTIC_MISMATCHES": 55,
    "MIXED_SCRIPT_ISSUES": 22,
    "CONTEXT_DEPENDENT_TRANSLATIONS": 29,
    "REMAINING_DUPLICATE_TRANSLATION_VARIATIONS": 96,
}:
    raise SystemExit(f"Unexpected assigned human group counts: {human_group_counts}")

# ---------------------------------------------------------------------------
# Build human_review_queue.csv (205 unique rows)
# ---------------------------------------------------------------------------
queue_records = []
for group_name in REVIEW_GROUP_ORDER:
    group_ids = sorted(
        (i for i, g in assigned_human_group.items() if g == group_name)
    )
    for line_id in group_ids:
        row = pending_by_id[line_id]
        assessed = assessment_by_id[line_id]
        source_queues = [q for q in assessed["human_review_queues"].split(";") if q]
        queue_records.append({
            "queue_item_id": "",
            "queue_order": 0,
            "review_group": group_name,
            "review_group_priority": REVIEW_GROUP_PRIORITY[group_name],
            "review_focus": REVIEW_GROUP_FOCUS[group_name],
            "original_line_id": str(line_id),
            "english": row["english"],
            "urdu": row["urdu"],
            "review_status": row["review_status"],
            "decision": row["decision"],
            "reviewer_notes": row["reviewer_notes"],
            "issue_categories": row["issue_categories"],
            "severity": row["severity"],
            "assessment_primary_category": assessed["primary_assessment_category"],
            "suggested_disposition": assessed["suggested_disposition"],
            "human_review_queues_source": ";".join(source_queues),
            "also_in_duplicate_variation_queue": (
                "YES"
                if "Q5_BATCH03_VARIATION_CHOICE" in source_queues
                and group_name != "REMAINING_DUPLICATE_TRANSLATION_VARIATIONS"
                else "NO"
            ),
            "context_risk_level": assessed["context_risk_level"],
            "context_reviewed_ids": assessed["context_reviewed_ids"],
            "context_reviewed_decisions": assessed["context_reviewed_decisions"],
            "context_review_note": assessed["context_review_note"],
            "human_review_rationale": assessed["human_review_rationale"],
        })

if len(queue_records) != 205:
    raise SystemExit("Human review queue must contain exactly 205 unique records")
for order, record in enumerate(queue_records, 1):
    record["queue_item_id"] = f"HRQ_{order:03d}"
    record["queue_order"] = order

queue_ids_in_order = [int(r["original_line_id"]) for r in queue_records]
if len(set(queue_ids_in_order)) != 205 or set(queue_ids_in_order) != human_ids:
    raise SystemExit("Human review queue IDs are not unique / do not match the 205-row set")
if any(r["review_status"] != "PENDING" or r["decision"] != "UNDECIDED" for r in queue_records):
    raise SystemExit("Human queue must preserve PENDING / UNDECIDED statuses")

OUTPUT_QUEUE_CSV.parent.mkdir(parents=True, exist_ok=True)
with OUTPUT_QUEUE_CSV.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=QUEUE_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(queue_records)

# ---------------------------------------------------------------------------
# Build cleanup_preview.csv (all 24,525 original line IDs, untouched text)
# ---------------------------------------------------------------------------
preview_records = []
preview_action_by_id: dict[int, str] = {}
preview_status_by_id: dict[int, str] = {}
for line_id in range(1, raw_count + 1):
    english = raw_english[line_id - 1]
    urdu = raw_urdu[line_id - 1]
    manual_row = manual_by_id.get(line_id)
    base = {
        "original_line_id": str(line_id),
        "english": english,
        "urdu": urdu,
        "source_group": "",
        "manual_review_status": "",
        "existing_decision": "",
        "existing_reviewer_notes": "",
        "issue_categories": "",
        "severity": "",
        "primary_assessment_category": "",
        "proposed_action": "",
        "proposed_final_dataset_status": "",
        "mechanical_rule": "",
        "r1_proposed_removal": "NO",
        "r2_additional_proposed_removal": "NO",
        "canonical_survivor": "NO",
        "proposed_canonical_line_id": "",
        "exact_pair_group_id": "",
        "exact_pair_role": "",
        "formatting_group_id": "",
        "formatting_group_type": "",
        "formatting_role_after_r1": "",
        "human_review_required": "NO",
        "human_review_group": "",
        "human_review_queues_source": "",
        "rationale": "",
    }

    if manual_row is None:
        base.update({
            "source_group": "UNFLAGGED_NON_CANDIDATE",
            "manual_review_status": "NOT_CANDIDATE",
            "primary_assessment_category": "UNFLAGGED_NON_CANDIDATE",
            "proposed_action": "KEEP_UNFLAGGED",
            "proposed_final_dataset_status": "KEEP_PREVIEW",
            "rationale": "Not a manual-review candidate; original pair untouched and retained as a preview keep.",
        })
    elif manual_row["review_status"] == "REVIEWED":
        decision = manual_row["decision"]
        action_map = {
            "KEEP": ("KEEP_PREVIOUSLY_REVIEWED_KEEP", "KEEP_PREVIEW", "PREVIOUSLY_REVIEWED_KEEP"),
            "REMOVE": ("EXCLUDE_PREVIOUSLY_REVIEWED_REMOVE", "REMOVE_PREVIEW", "PREVIOUSLY_REVIEWED_REMOVE"),
            "REVIEW": ("HOLD_PREVIOUSLY_REVIEWED_REVIEW", "HOLD_PREVIEW", "PREVIOUSLY_REVIEWED_REVIEW"),
        }
        action, status, primary = action_map[decision]
        rationale = {
            "KEEP": "Previously finalized manual decision KEEP preserved unchanged; preview keep.",
            "REMOVE": "Previously finalized manual decision REMOVE preserved unchanged; preview exclusion.",
            "REVIEW": "Previously finalized manual decision REVIEW preserved unchanged; still held out of preview.",
        }[decision]
        base.update({
            "source_group": "PREVIOUSLY_REVIEWED",
            "manual_review_status": "REVIEWED",
            "existing_decision": decision,
            "existing_reviewer_notes": manual_row["reviewer_notes"],
            "issue_categories": manual_row["issue_categories"],
            "severity": manual_row["severity"],
            "primary_assessment_category": primary,
            "proposed_action": action,
            "proposed_final_dataset_status": status,
            "rationale": rationale,
        })
    else:
        assessed = assessment_by_id[line_id]
        base.update({
            "source_group": "PENDING_ASSESSED",
            "manual_review_status": "PENDING",
            "existing_decision": "UNDECIDED",
            "existing_reviewer_notes": manual_row["reviewer_notes"],
            "issue_categories": manual_row["issue_categories"],
            "severity": manual_row["severity"],
            "primary_assessment_category": assessed["primary_assessment_category"],
            "exact_pair_group_id": assessed["exact_pair_group_id"],
            "exact_pair_role": assessed["exact_pair_role"],
            "formatting_group_id": assessed["formatting_group_id"],
            "formatting_group_type": assessed["formatting_group_type"],
            "human_review_queues_source": assessed["human_review_queues"],
        })

        if line_id in r1_removal_ids:
            exact = exact_info[line_id]
            base.update({
                "proposed_action": "REMOVE_PROPOSED_R1",
                "proposed_final_dataset_status": "REMOVE_PREVIEW",
                "mechanical_rule": "R1",
                "r1_proposed_removal": "YES",
                "proposed_canonical_line_id": str(exact["canonical_id"]),
                "rationale": (
                    f"Exact duplicate of lower-ID canonical line {exact['canonical_id']} "
                    f"in {exact['group_id']}; R1 marks this redundant copy for removal."
                ),
            })
        elif line_id in r2_removal_ids:
            canonical_id = formatting_after_r1_canonical[line_id]
            base.update({
                "proposed_action": "REMOVE_PROPOSED_R2",
                "proposed_final_dataset_status": "REMOVE_PREVIEW",
                "mechanical_rule": "R2",
                "r2_additional_proposed_removal": "YES",
                "proposed_canonical_line_id": str(canonical_id),
                "rationale": (
                    f"Strict normalized formatting duplicate after R1; R2 removes this variant "
                    f"in favor of lower-ID surviving canonical line {canonical_id}."
                ),
            })
        elif line_id in human_ids:
            group_name = assigned_human_group[line_id]
            base.update({
                "proposed_action": "HOLD_HUMAN_REVIEW",
                "proposed_final_dataset_status": "HOLD_PREVIEW",
                "human_review_required": "YES",
                "human_review_group": group_name,
                "rationale": assessed["human_review_rationale"],
            })
        else:
            base.update({
                "proposed_action": "KEEP_PROPOSED_SAFE",
                "proposed_final_dataset_status": "KEEP_PREVIEW",
                "rationale": "Survives R1/R2 and is not in the new human-review queue; preview keep candidate.",
            })

        if line_id in formatting_info:
            base["formatting_role_after_r1"] = formatting_after_r1_role.get(
                line_id, "NOT_APPLICABLE"
            )
        if line_id in combined_canonical_ids:
            base["canonical_survivor"] = "YES"
            if not base["proposed_canonical_line_id"]:
                base["proposed_canonical_line_id"] = str(line_id)

    preview_records.append(base)
    preview_action_by_id[line_id] = base["proposed_action"]
    preview_status_by_id[line_id] = base["proposed_final_dataset_status"]

if len(preview_records) != raw_count:
    raise SystemExit("Cleanup preview must contain one row for every raw corpus line")
if sorted(int(r["original_line_id"]) for r in preview_records) != list(range(1, raw_count + 1)):
    raise SystemExit("Cleanup preview lost or duplicated an original line ID")

with OUTPUT_PREVIEW_CSV.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=PREVIEW_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(preview_records)

# ---------------------------------------------------------------------------
# Read back and validate the two generated CSV files
# ---------------------------------------------------------------------------
saved_preview = read_csv(OUTPUT_PREVIEW_CSV)
saved_queue = read_csv(OUTPUT_QUEUE_CSV)

if len(saved_preview) != raw_count or list(saved_preview[0].keys()) != PREVIEW_COLUMNS:
    raise SystemExit("cleanup_preview.csv failed row-count or schema validation")
if [int(r["original_line_id"]) for r in saved_preview] != list(range(1, raw_count + 1)):
    raise SystemExit("cleanup_preview.csv line IDs must be contiguous 1..24525 in order")
for line_id, row in enumerate(saved_preview, 1):
    if row["english"] != raw_english[line_id - 1] or row["urdu"] != raw_urdu[line_id - 1]:
        raise SystemExit(f"cleanup_preview.csv broke English-Urdu alignment at line {line_id}")
    manual_row = manual_by_id.get(line_id)
    if manual_row is None:
        if row["source_group"] != "UNFLAGGED_NON_CANDIDATE":
            raise SystemExit(f"Non-candidate source group mismatch at line {line_id}")
    else:
        for preview_field, manual_field in (
            ("issue_categories", "issue_categories"),
            ("severity", "severity"),
            ("manual_review_status", "review_status"),
            ("existing_decision", "decision"),
            ("existing_reviewer_notes", "reviewer_notes"),
            ("english", "english"),
            ("urdu", "urdu"),
        ):
            if row[preview_field] != manual_row[manual_field]:
                raise SystemExit(
                    f"cleanup_preview.csv does not preserve {manual_field} at line {line_id}"
                )

if len(saved_queue) != 205 or list(saved_queue[0].keys()) != QUEUE_COLUMNS:
    raise SystemExit("human_review_queue.csv failed row-count or schema validation")
saved_queue_ids = [int(r["original_line_id"]) for r in saved_queue]
if len(set(saved_queue_ids)) != 205 or set(saved_queue_ids) != human_ids:
    raise SystemExit("human_review_queue.csv failed unique-ID validation")
for row in saved_queue:
    line_id = int(row["original_line_id"])
    manual_row = pending_by_id[line_id]
    if (
        row["english"] != manual_row["english"]
        or row["urdu"] != manual_row["urdu"]
        or row["review_status"] != "PENDING"
        or row["decision"] != "UNDECIDED"
        or row["reviewer_notes"] != ""
    ):
        raise SystemExit(f"Human queue failed preserved-text/status validation at line {line_id}")

preview_action_counts = Counter(r["proposed_action"] for r in saved_preview)
preview_status_counts = Counter(r["proposed_final_dataset_status"] for r in saved_preview)
preview_rule_counts = Counter(r["mechanical_rule"] for r in saved_preview if r["mechanical_rule"])
r1_flag_ids = {int(r["original_line_id"]) for r in saved_preview if r["r1_proposed_removal"] == "YES"}
r2_flag_ids = {int(r["original_line_id"]) for r in saved_preview if r["r2_additional_proposed_removal"] == "YES"}
canonical_flag_ids = {int(r["original_line_id"]) for r in saved_preview if r["canonical_survivor"] == "YES"}
preview_human_ids = {int(r["original_line_id"]) for r in saved_preview if r["human_review_required"] == "YES"}
preview_remove_ids = {
    int(r["original_line_id"])
    for r in saved_preview
    if r["proposed_final_dataset_status"] == "REMOVE_PREVIEW"
}
preview_existing_remove_ids = {
    int(r["original_line_id"])
    for r in saved_preview
    if r["proposed_action"] == "EXCLUDE_PREVIOUSLY_REVIEWED_REMOVE"
}

if r1_flag_ids != r1_removal_ids or len(r1_flag_ids) != 353:
    raise SystemExit("Preview R1 flags do not match the 353-row R1 removal set")
if r2_flag_ids != r2_removal_ids or len(r2_flag_ids) != 19:
    raise SystemExit("Preview R2 flags do not match the 19-row R2 removal set")
if r1_flag_ids & r2_flag_ids:
    raise SystemExit("A row cannot be both an R1 removal and an R2 removal")
if r1_flag_ids & r2_flag_ids or (r1_flag_ids | r2_flag_ids) != r1_r2_removal_ids:
    raise SystemExit("Preview proposed removals do not equal 372 unique rows")
if canonical_flag_ids != combined_canonical_ids or len(canonical_flag_ids) != 350:
    raise SystemExit("Preview canonical survivor flags do not match the 350-row set")
if preview_human_ids != human_ids or len(preview_human_ids) != 205:
    raise SystemExit("Preview human-review flags do not match the 205-row queue")
if (r1_r2_removal_ids & human_ids) or (r1_r2_removal_ids & set(reviewed_by_id)):
    raise SystemExit("Proposed mechanical removal overlaps a human queue or reviewed row")
if saved_queue_ids != [
    int(row["original_line_id"]) for row in queue_records
]:
    raise SystemExit("Saved human queue order changed unexpectedly")

preview_action_counts_expected = {
    "KEEP_UNFLAGGED": 20848,
    "KEEP_PREVIOUSLY_REVIEWED_KEEP": 100,
    "EXCLUDE_PREVIOUSLY_REVIEWED_REMOVE": 93,
    "HOLD_PREVIOUSLY_REVIEWED_REVIEW": 44,
    "REMOVE_PROPOSED_R1": 353,
    "REMOVE_PROPOSED_R2": 19,
    "HOLD_HUMAN_REVIEW": 205,
    "KEEP_PROPOSED_SAFE": 2863,
}
if preview_action_counts != preview_action_counts_expected:
    raise SystemExit(f"Unexpected preview action counts: {preview_action_counts}")
if preview_status_counts != {
    "KEEP_PREVIEW": 23811,
    "HOLD_PREVIEW": 249,
    "REMOVE_PREVIEW": 465,
}:
    raise SystemExit(f"Unexpected preview status counts: {preview_status_counts}")

reviewed_decision_saved = Counter(
    row["existing_decision"]
    for row in saved_preview
    if row["manual_review_status"] == "REVIEWED"
)
if reviewed_decision_saved != {"KEEP": 100, "REMOVE": 93, "REVIEW": 44}:
    raise SystemExit("Previously reviewed decisions changed in cleanup preview")
if preview_existing_remove_ids != {
    int(row["original_line_id"]) for row in reviewed_rows if row["decision"] == "REMOVE"
}:
    raise SystemExit("Previously reviewed REMOVE mapping changed in preview")

# ---------------------------------------------------------------------------
# Report statistics
# ---------------------------------------------------------------------------
generated_date = date.today().isoformat()
r1_primary_counts = Counter(
    assessment_by_id[i]["primary_assessment_category"] for i in r1_removal_ids
)
r2_primary_counts = Counter(
    assessment_by_id[i]["primary_assessment_category"] for i in r2_removal_ids
)
combined_primary_counts = Counter(
    assessment_by_id[i]["primary_assessment_category"] for i in r1_r2_removal_ids
)
r1_group_sizes = Counter(len(group["ids"]) for group in exact_groups_out)
superseded_exact_canonicals = sorted(r1_canonical_ids & r2_removal_ids)
superseded_pairs = [
    (line_id, formatting_after_r1_canonical[line_id], formatting_info[line_id]["group_id"])
    for line_id in superseded_exact_canonicals
]
source_queue_counts = {name: len(ids) for name, ids in source_queue_members.items()}
existing_reviewed_counts = Counter(row["decision"] for row in reviewed_rows)
priority_manual_decisions = Counter(
    reviewed_by_id[int(r["original_line_id"])]["decision"] for r in priority_rows
)
deferred_manual_decisions = Counter(
    reviewed_by_id[int(r["original_line_id"])]["decision"] for r in deferred_rows
)
priority_placeholders = [
    r["original_line_id"] for r in priority_rows
    if r["triage_decision"] != reviewed_by_id[int(r["original_line_id"])]["decision"]
]
deferred_placeholders = [
    r["original_line_id"] for r in deferred_rows
    if r["reviewer_decision"] != reviewed_by_id[int(r["original_line_id"])]["decision"]
]
context_high_concern_ids = sorted(
    i for i in human_ids
    if assessment_by_id[i]["context_risk_level"] == "HIGH_CONCERN"
)
context_quick_check_ids = sorted(
    i for i in human_ids
    if assessment_by_id[i]["context_risk_level"] == "QUICK_CHECK"
)
semantic_canonical_ids = sorted(
    i for i in combined_canonical_ids
    if assessment_by_id[i]["primary_assessment_category"] == "POSSIBLE_SEMANTIC_MISMATCH"
)
r1_semantic_groups = []
for group in exact_groups_out:
    flagged = [
        i for i in group["ids"]
        if "POSSIBLE_SEMANTIC_MISMATCH" in assessment_by_id[i]["issue_categories"]
    ]
    if flagged:
        r1_semantic_groups.append((group, flagged))

assert len(context_high_concern_ids) == 9
assert len(context_quick_check_ids) == 20
assert len(r1_semantic_groups) == 3
# The six formatting-group rows already removed by R1 are not re-counted by R2.
r1_formatting_rows = sorted(i for i in formatting_info if i in r1_removal_ids)
assert len(r1_formatting_rows) == 6

lines = []
w = lines.append
w("# Phase 4 — Final Cleaning Preview Validation Report")
w("")
w(f"- **Generated:** {generated_date} by `scripts/prepare_final_cleanup_preview.py`")
w("- **Phase:** 4 — Final Dataset Preparation, **dry-run cleaning preview only**")
w("- **Inputs read (unchanged):** `data/processed/manual_review.csv`, `data/processed/duplicate_review_priority.csv`, `data/processed/duplicate_review_deferred.csv`, `data/processed/final_pending_review_summary.csv`, and both immutable raw corpus files.")
w("- **Outputs created:**")
w("  - `data/processed/cleanup_preview.csv` — all **24,525** original line IDs with exact original text and proposed preview actions")
w("  - `data/processed/human_review_queue.csv` — **205** unique pending rows in five review groups")
w("  - `reports/final_cleanup_preview.md` — this validation report")
w("- **Not done:** no records deleted; no raw corpus file modified; no change to `manual_review.csv`; no translation repaired; no final training dataset created; no model training started.")
w("")

w("## 1. Executive Summary")
w("")
w("| Metric | Result |")
w("|---|---:|")
w(f"| Original aligned corpus pairs | {raw_count:,} |")
w(f"| Manual-review candidates | {len(manual_rows):,} ({len(reviewed_rows)} reviewed + {len(pending_rows)} pending) |")
w(f"| Previously reviewed decisions preserved | KEEP {existing_reviewed_counts['KEEP']}, REMOVE {existing_reviewed_counts['REMOVE']}, REVIEW {existing_reviewed_counts['REVIEW']} |")
w(f"| R1 redundant exact copies marked | **{len(r1_removal_ids)}** |")
w(f"| R2 additional formatting variants marked after R1 | **{len(r2_removal_ids)}** |")
w(f"| Total unique proposed mechanical removals | **{len(r1_r2_removal_ids)}** |")
w(f"| Combined canonical survivors | **{len(combined_canonical_ids)}** ({len(combined_canonical_ids) - len(semantic_canonical_ids)} safe + {len(semantic_canonical_ids)} semantic-held) |")
w(f"| Human-review queue unique records | **{len(human_ids)}** |")
w(f"| Preview status: KEEP / HOLD / REMOVE | {preview_status_counts['KEEP_PREVIEW']:,} / {preview_status_counts['HOLD_PREVIEW']:,} / {preview_status_counts['REMOVE_PREVIEW']:,} |")
w("")
w("All ten requested validation checks **PASS**. The preview keeps every original line ID and every original English–Urdu pair intact; proposed removals and holds are annotations only.")
w("")

w("## 2. Proposed Preview Actions")
w("")
w("`cleanup_preview.csv` contains one row for every original raw corpus line, in original line order. The status columns are previews, not destructive edits.")
w("")
w("| Proposed action | Rows | Preview status | Meaning |")
w("|---|---:|---|---|")
action_meaning = {
    "KEEP_UNFLAGGED": ("KEEP_PREVIEW", "Unflagged non-candidate pair; untouched."),
    "KEEP_PREVIOUSLY_REVIEWED_KEEP": ("KEEP_PREVIEW", "Existing finalized `KEEP`; preserved."),
    "EXCLUDE_PREVIOUSLY_REVIEWED_REMOVE": ("REMOVE_PREVIEW", "Existing finalized `REMOVE`; preserved, not a new R1/R2 removal."),
    "HOLD_PREVIOUSLY_REVIEWED_REVIEW": ("HOLD_PREVIEW", "Existing finalized `REVIEW`; preserved as held."),
    "REMOVE_PROPOSED_R1": ("REMOVE_PREVIEW", "New deterministic R1 exact-duplicate copy removal."),
    "REMOVE_PROPOSED_R2": ("REMOVE_PREVIEW", "New deterministic R2 strict-formatting variant removal after R1."),
    "HOLD_HUMAN_REVIEW": ("HOLD_PREVIEW", "In the new 205-row human-review queue."),
    "KEEP_PROPOSED_SAFE": ("KEEP_PREVIEW", "Pending row surviving R1/R2 and not requiring new human review."),
}
for action in [
    "KEEP_UNFLAGGED",
    "KEEP_PREVIOUSLY_REVIEWED_KEEP",
    "EXCLUDE_PREVIOUSLY_REVIEWED_REMOVE",
    "HOLD_PREVIOUSLY_REVIEWED_REVIEW",
    "REMOVE_PROPOSED_R1",
    "REMOVE_PROPOSED_R2",
    "HOLD_HUMAN_REVIEW",
    "KEEP_PROPOSED_SAFE",
]:
    status, meaning = action_meaning[action]
    w(f"| `{action}` | {preview_action_counts[action]:,} | `{status}` | {meaning} |")
w(f"| **Total** | **{len(saved_preview):,}** | | |")
w("")
w(f"Preview-status subtotals: **KEEP_PREVIEW = {preview_status_counts['KEEP_PREVIEW']:,}** (20,848 unflagged + 100 prior KEEP + 2,863 safe pending), **HOLD_PREVIEW = {preview_status_counts['HOLD_PREVIEW']:,}** (44 prior REVIEW + 205 new human queue), **REMOVE_PREVIEW = {preview_status_counts['REMOVE_PREVIEW']:,}** (93 prior REMOVE + 372 new R1/R2). These are preview annotations; no final training split or dataset file was created.")
w("")

w("## 3. Deterministic Rule R1 — Exact Duplicates")
w("")
w("**Rule definition:** group `PENDING` records by exact `(english, urdu)` equality; for every group of size ≥ 2, retain the lowest numeric `original_line_id` as canonical and mark all other rows as redundant copies. Raw text is compared exactly; no normalization is used in R1.")
w("")
w("| R1 metric | Value |")
w("|---|---:|")
w(f"| Exact duplicate groups | {len(exact_groups_out)} |")
w(f"| Rows in exact duplicate groups | {len(exact_info)} |")
w(f"| Canonical rows retained before R2 | {len(r1_canonical_ids)} |")
w(f"| Redundant copies marked for removal | **{len(r1_removal_ids)}** |")
w("")
w("Group-size distribution: " + ", ".join(f"{size} rows: {count} groups" for size, count in sorted(r1_group_sizes.items())) + ".")
w("")
w("| R1 removed-copy primary categories | Rows |")
w("|---|---:|")
for primary, count in r1_primary_counts.most_common():
    w(f"| `{primary}` | {count} |")
w(f"| **Total R1 removals** | **{len(r1_removal_ids)}** |")
w("")
semantic_canonical_list = ", ".join(str(g["canonical_id"]) for g, _ in r1_semantic_groups)
semantic_extra_list = ", ".join(
    str(i) for g, ids in r1_semantic_groups for i in ids if i != g["canonical_id"]
)
w(f"Three exact groups also carry semantic flags: the canonical rows {semantic_canonical_list} remain in the semantic-review queue, while the higher-ID identical copies {semantic_extra_list} are removed under R1 as redundant copies. Exact duplicate group IDs, roles, and canonical IDs are recorded per row in `cleanup_preview.csv`.")
w("")
w("**R1 redundant-copy IDs:**")
w("")
w("```text")
w(id_list(r1_removal_ids))
w("```")
w("")

w("## 4. Deterministic Rule R2 — Minor Punctuation/Spacing Variants After R1")
w("")
w("**Rule definition:** after applying R1, inspect remaining pending rows in strict normalized formatting groups. A group is eligible only when raw English is identical and normalized Urdu is identical while raw Urdu differs, or raw Urdu is identical and normalized English is identical while raw English differs. Each group retains the lowest numeric surviving ID. Rows with different translations are never grouped, so valid alternative translations are protected.")
w("")
w("Detection normalization (never written back): Urdu NFC, yeh/kaf/heh/alef spelling unification, diacritic/tatweel/zero-width/bidi/punctuation removal, whitespace collapse; English NFKC, lowercase, curly-apostrophe normalization, punctuation removal, whitespace collapse.")
w("")
w("| R2 metric | Value |")
w("|---|---:|")
w(f"| Strict normalized formatting groups detected | {len(formatting_groups_out)} |")
w(f"| Pending rows originally in those groups | {len(formatting_info)} |")
w(f"| Variants already removed by R1 (not re-counted by R2) | {len(r1_formatting_rows)} |")
w(f"| Groups consolidated by R2 after R1 | {len(r2_groups_applied)} |")
w(f"| **Additional unique R2 removals** | **{len(r2_removal_ids)}** |")
w("")
w("| Formatting group | Type | R1-removed before R2 | R2 canonical survivor | Additional R2 removals |")
w("|---|---|---|---:|---|")
for group in r2_groups_applied:
    overlaps = ", ".join(str(i) for i in group["r1_overlap_ids"]) or "—"
    removed = ", ".join(str(i) for i in group["removed_ids"]) or "—"
    type_label = "Urdu orthographic/punctuation" if group["group_type"] == "URDU_FORMAT_ORTHO_VARIANT" else "English punctuation/spacing"
    w(f"| `{group['group_id']}` | {type_label} | {overlaps} | {group['canonical_id']} | {removed} |")
w("")
w("| R2 removed ID | R2 canonical ID | Group | Primary category | Note |")
w("|---:|---:|---|---|---|")
for line_id in sorted(r2_removal_ids):
    canonical_id = formatting_after_r1_canonical[line_id]
    group_id = formatting_info[line_id]["group_id"]
    primary = assessment_by_id[line_id]["primary_assessment_category"]
    note = (
        "Exact-pair canonical superseded by lower-ID formatting canonical under R2."
        if line_id in r1_canonical_ids
        else "Formatting-primary variant removed under R2."
    )
    w(f"| {line_id} | {canonical_id} | `{group_id}` | `{primary}` | {note} |")
w("")
w("**R2 additional removal IDs:**")
w("")
w("```text")
w(id_list(r2_removal_ids))
w("```")
w("")

w("## 5. Combined R1+R2 Accounting")
w("")
w("| Metric | Exact-primary | Semantic-primary | Formatting-primary | Total |")
w("|---|---:|---:|---:|---:|")
w(f"| R1 redundant copies | {r1_primary_counts['EXACT_DUPLICATE_PAIR']} | {r1_primary_counts['POSSIBLE_SEMANTIC_MISMATCH']} | {r1_primary_counts['MINOR_FORMATTING_PROBLEM']} | {len(r1_removal_ids)} |")
w(f"| R2 additional removals | {r2_primary_counts['EXACT_DUPLICATE_PAIR']} | {r2_primary_counts['POSSIBLE_SEMANTIC_MISMATCH']} | {r2_primary_counts['MINOR_FORMATTING_PROBLEM']} | {len(r2_removal_ids)} |")
w(f"| **Total unique proposed removals** | **{combined_primary_counts['EXACT_DUPLICATE_PAIR']}** | **{combined_primary_counts['POSSIBLE_SEMANTIC_MISMATCH']}** | **{combined_primary_counts['MINOR_FORMATTING_PROBLEM']}** | **{len(r1_r2_removal_ids)}** |")
w("")
w("| Combined canonical survivors | Rows |")
w("|---|---:|")
for primary in ["EXACT_DUPLICATE_PAIR", "MINOR_FORMATTING_PROBLEM", "POSSIBLE_SEMANTIC_MISMATCH"]:
    w(f"| `{primary}` | {canonical_primary_counts[primary]} |")
w(f"| **Total canonical survivors** | **{len(combined_canonical_ids)}** |")
w("")
superseded_text = "; ".join(
    f"`{old}` superseded by `{new}` in `{group}`" for old, new, group in superseded_pairs
)
w(f"Of the 337 R1 canonicals, two are replaced under R2 by a lower-ID formatting canonical ({superseded_text}). The combined survivor set therefore has 337 − 2 + 15 = **350** canonical rows: 332 exact-primary, 15 formatting-primary, and 3 semantic-flagged canonicals held for human review (347 safe canonicals).")
w("")

w("## 6. Human Review Queue")
w("")
w(f"`human_review_queue.csv` contains **{len(saved_queue)}** unique rows in five user-requested groups. Two batch-03 valid-variation rows (`9279`, `14616`) also belong to the context-linked assessment queue; they are assigned once to `CONTEXT_DEPENDENT_TRANSLATIONS` to preserve uniqueness and carry `also_in_duplicate_variation_queue=YES`. The source Q5 variation count is 98; after these 2 overlap rows are counted once in context, the remaining duplicate-variation group contains **96** rows.")
w("")
w("| Queue priority | Review group | Unique rows | Source Phase 3 queue(s) | Review focus |")
w("|---:|---|---:|---|---|")
source_mapping_label = {
    "CLEAR_DEFECTS": "`Q1_CLEAR_DEFECT_CONFIRM` (3)",
    "SEMANTIC_MISMATCHES": "`Q2_SEMANTIC_MISMATCH` (55)",
    "MIXED_SCRIPT_ISSUES": "`Q3_MIXED_SCRIPT` (22)",
    "CONTEXT_DEPENDENT_TRANSLATIONS": "`Q4_CONTEXT_LINKED` (29; includes 2 Q4/Q5 overlap rows)",
    "REMAINING_DUPLICATE_TRANSLATION_VARIATIONS": "`Q5_BATCH03_VARIATION_CHOICE` (98 total; 96 remaining after the 2 overlap rows are assigned to context)",
}
for group_name in REVIEW_GROUP_ORDER:
    w(f"| {REVIEW_GROUP_PRIORITY[group_name]} | `{group_name}` | {human_group_counts[group_name]} | {source_mapping_label[group_name]} | {REVIEW_GROUP_FOCUS[group_name]} |")
w(f"| | **Total unique rows** | **{len(human_ids)}** | | |")
w("")
w(f"Source-queue union verification: Q1 {source_queue_counts['Q1_CLEAR_DEFECT_CONFIRM']} + Q2 {source_queue_counts['Q2_SEMANTIC_MISMATCH']} + Q3 {source_queue_counts['Q3_MIXED_SCRIPT']} + Q4 {source_queue_counts['Q4_CONTEXT_LINKED']} + Q5 {source_queue_counts['Q5_BATCH03_VARIATION_CHOICE']} − 2 overlap = **205** unique records.")
w("")
w("| Human queue group | IDs |")
w("|---|---|")
for group_name in REVIEW_GROUP_ORDER:
    group_ids = sorted(i for i, g in assigned_human_group.items() if g == group_name)
    w(f"| `{group_name}` | {id_list(group_ids)} |")
w("")
w(f"Context-dependent priority notes: **{len(context_high_concern_ids)} HIGH_CONCERN** rows ({id_list(context_high_concern_ids)}) and **{len(context_quick_check_ids)} QUICK_CHECK** rows. Three semantic-flagged canonical rows ({id_list(semantic_canonical_ids)}) remain in the semantic queue. All 205 rows preserve `review_status=PENDING`, `decision=UNDECIDED`, original IDs, and exact original English/Urdu text.")
w("")

w("## 7. Prior Review Files and Decision Preservation")
w("")
w("Both named prior duplicate-review files were read and cross-checked against `manual_review.csv` and the raw corpus. Their placeholder cells do not overwrite current finalized manual decisions.")
w("")
w("| File | Rows | All rows REVIEWED in manual? | Manual decisions among these rows | Decision-column match to manual | Placeholder cells (manual is authoritative) |")
w("|---|---:|---|---|---:|---|")
w(f"| `duplicate_review_priority.csv` | {len(priority_rows)} | YES | KEEP {priority_manual_decisions['KEEP']}, REMOVE {priority_manual_decisions['REMOVE']}, REVIEW {priority_manual_decisions['REVIEW']} | {priority_decision_matches}/63 | {id_list(priority_placeholders)} still `PENDING` in triage column; manual decision remains `REMOVE` |")
w(f"| `duplicate_review_deferred.csv` | {len(deferred_rows)} | YES | KEEP {deferred_manual_decisions['KEEP']}, REMOVE {deferred_manual_decisions['REMOVE']}, REVIEW {deferred_manual_decisions['REVIEW']} | {deferred_decision_matches}/34 | {id_list(deferred_placeholders)} still `PENDING` context placeholders; manual decisions preserved |")
w("")
w(f"`manual_review.csv` remains byte-for-byte unchanged: **3,677** rows, **237 REVIEWED** (KEEP 100, REMOVE 93, REVIEW 44), and **3,440 PENDING** (`UNDECIDED`). No reviewed row is present in R1, R2, or the new 205-row human queue.")
w("")

w("## 8. Required Validation Checks")
w("")
w("| # | Required check | Result | Verification evidence |")
w("|---:|---|---|---|")
w(f"| 1 | All original files remain unchanged | **PASS** | All {len(EXPECTED_CORE_HASHES)} core input SHA-256 hashes matched before and after; before/after SHA-256 snapshot of {len(PRE_SNAPSHOT)} protected project files matched exactly. `manual_review.csv` hash remains `7022a1b2...a2229f`; raw corpus hashes unchanged. |")
w(f"| 2 | No English–Urdu alignment is broken | **PASS** | Preview has {len(saved_preview):,} rows in line order 1..24,525; every row's English and Urdu exactly matches the corresponding raw corpus line at index `line_id - 1`; all manual candidate texts match raw and are preserved. |")
w(f"| 3 | No original line IDs are lost | **PASS** | Cleanup preview contains every integer ID 1..24,525 exactly once, including all 3,677 manual candidates and all proposed removals/holds (as annotations); human queue contains 205 unique original IDs. |")
w(f"| 4 | R1 identifies exactly 353 redundant copies | **PASS** | R1 exact grouping: {len(exact_groups_out)} groups, {len(exact_info)} rows, {len(r1_canonical_ids)} lowest-ID canonicals, **{len(r1_removal_ids)}** redundant copies; matches Phase 3 assessment R1 set exactly. |")
w(f"| 5 | R2 identifies exactly 19 additional unique removals | **PASS** | After R1, {len(r2_groups_applied)} strict formatting groups retain lowest surviving IDs and remove **{len(r2_removal_ids)}** variants; R1∩R2 = empty; matches Phase 3 R2 set exactly. |")
w(f"| 6 | Total proposed removals equal 372 | **PASS** | 353 R1 + 19 R2 = **372** unique IDs; preview `r1_proposed_removal=YES` count 353, `r2_additional_proposed_removal=YES` count 19; total 372. |")
w(f"| 7 | Canonical survivor count is 350 | **PASS** | Combined canonical survivors = **350** (332 exact-primary + 15 formatting-primary + 3 semantic-flagged held): 337 R1 canonicals − 2 R2-superseded + 15 new formatting canonicals. |")
w(f"| 8 | Human-review queue contains 205 unique records | **PASS** | `human_review_queue.csv` has **205** rows, 205 unique IDs; groups 3 + 55 + 22 + 29 + 96 = 205; all are PENDING and disjoint from proposed removals and reviewed rows. |")
w(f"| 9 | No previously reviewed decision is overwritten | **PASS** | `manual_review.csv` unchanged; preview preserves REVIEWED decision counts KEEP 100, REMOVE 93, REVIEW 44 and original notes; priority/deferred files unchanged; reviewed decisions never appear in new removal/hold sets. |")
w(f"| 10 | No duplicate removal overlaps with another removal | **PASS** | `R1_removal ∩ R2_removal = ∅`; 372 unique proposed removal IDs; proposed removals are also disjoint from the 205 human queue and all 237 reviewed rows; no ID appears twice within either output CSV. |")
w("")
w("### Additional Validation Notes")
w("")
w(f"- **Review-queue source conflicts resolved without duplicates:** Q4/Q5 overlap contains exactly `9279` and `14616`; both appear once, in the context group, with explicit source-queue and `also_in_duplicate_variation_queue=YES` columns.")
w("- **No translation repairs or normalization writes:** R2 normalization was used only to detect strict formatting duplicates. All original strings remain exact in both previews and in the raw corpus.")
w("- **No final dataset created:** `cleanup_preview.csv` is a full 24,525-row preview with KEEP/HOLD/REMOVE annotations; it is not a filtered training dataset. No training command was run.")
w("- **CSV row-order/preservation validation:** cleanup preview row order is 1..24,525; human queue is ordered by group priority 1–5 and ascending `original_line_id` within each group (`queue_item_id` HRQ_001..HRQ_205).")
w("")

w("## 9. Output Files")
w("")
w("| File | Rows | Purpose |")
w("|---|---:|---|")
w(f"| `data/processed/cleanup_preview.csv` | {len(saved_preview):,} | Full-corpus dry-run preview with proposed R1/R2 removals, canonical survivors, human hold annotations, and preserved source text. |")
w(f"| `data/processed/human_review_queue.csv` | {len(saved_queue):,} | Unique 205-record human-review queue grouped into five review categories. |")
w("| `reports/final_cleanup_preview.md` | — | This complete validation report. |")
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
        path
        for path in sorted(set(PRE_SNAPSHOT) | set(POST_SNAPSHOT))
        if PRE_SNAPSHOT.get(path) != POST_SNAPSHOT.get(path)
    ]
    raise SystemExit(f"Protected files changed during run: {changed}")
for rel_path, expected in EXPECTED_CORE_HASHES.items():
    actual = sha256(PROJECT_ROOT / rel_path)
    if actual != expected:
        raise SystemExit(f"Post-run input integrity failure: {rel_path}: {actual} != {expected}")

report_saved = OUTPUT_REPORT.read_text(encoding="utf-8")
required_report_tokens = [
    "All ten requested validation checks **PASS**",
    "**PASS**",
    "353",
    "19",
    "372",
    "350",
    "205",
    "24,525",
    "No final dataset created",
    "No translation repairs or normalization writes",
]
for token in required_report_tokens:
    if token not in report_saved:
        raise SystemExit(f"Validation report missing expected token: {token}")
if "Solid" in report_saved:
    raise SystemExit("Unexpected draft word in validation report")

# Final on-disk checks.
final_preview = read_csv(OUTPUT_PREVIEW_CSV)
final_queue = read_csv(OUTPUT_QUEUE_CSV)
assert len(final_preview) == 24525
assert len(final_queue) == 205
assert len({r["original_line_id"] for r in final_preview}) == 24525
assert len({r["original_line_id"] for r in final_queue}) == 205
assert sum(r["r1_proposed_removal"] == "YES" for r in final_preview) == 353
assert sum(r["r2_additional_proposed_removal"] == "YES" for r in final_preview) == 19
assert sum(r["canonical_survivor"] == "YES" for r in final_preview) == 350
assert sum(r["human_review_required"] == "YES" for r in final_preview) == 205
assert sum(r["proposed_final_dataset_status"] == "REMOVE_PREVIEW" for r in final_preview) == 465
assert sum(r["proposed_final_dataset_status"] == "HOLD_PREVIEW" for r in final_preview) == 249
assert sum(r["proposed_final_dataset_status"] == "KEEP_PREVIEW" for r in final_preview) == 23811

print("Final cleaning preview preparation complete (dry-run)")
print(f"  Original pairs preserved: {len(final_preview):,}")
print(f"  R1 redundant copies proposed for removal: {len(r1_removal_ids):,}")
print(f"  R2 additional unique variants proposed for removal: {len(r2_removal_ids):,}")
print(f"  Total unique proposed removals: {len(r1_r2_removal_ids):,}")
print(f"  Combined canonical survivors: {len(combined_canonical_ids):,} (347 safe + 3 semantic-held)")
print(f"  Human-review queue unique rows: {len(final_queue):,}")
print(f"    " + "; ".join(f"{g}={human_group_counts[g]}" for g in REVIEW_GROUP_ORDER))
print(f"  Preview statuses: KEEP {preview_status_counts['KEEP_PREVIEW']:,}, HOLD {preview_status_counts['HOLD_PREVIEW']:,}, REMOVE {preview_status_counts['REMOVE_PREVIEW']:,}")
print(f"  Outputs created:")
print(f"    {OUTPUT_PREVIEW_CSV.relative_to(PROJECT_ROOT)}")
print(f"    {OUTPUT_QUEUE_CSV.relative_to(PROJECT_ROOT)}")
print(f"    {OUTPUT_REPORT.relative_to(PROJECT_ROOT)}")
print(f"  Protected existing files verified unchanged: {len(POST_SNAPSHOT)}")
print("  Validation checks 1-10: PASS")
