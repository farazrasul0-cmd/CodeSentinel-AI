"""Deterministic predictor fingerprinting, duplicate detection, and conflict analysis."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass

from ml_engine.research.data.validation import ValidatedRow

MISSING_CANONICAL_TOKEN = "<MISSING>"


@dataclass(frozen=True)
class FingerprintedRow:
    """Validated observation enriched with canonical predictor fingerprint and group_id."""

    source_row_index: int
    row_id: str
    target: int
    predictor_fingerprint: str
    exact_row_fingerprint: str
    group_id: str


@dataclass(frozen=True)
class DuplicateConflictSummary:
    """Duplicate and conflicting-label breakdown preserving all observations."""

    total_valid_observations: int
    distinct_predictor_vectors: int
    exact_duplicate_groups: int
    exact_duplicate_extra_rows: int
    exact_duplicate_total_rows: int
    identical_predictor_identical_label_groups: int
    identical_predictor_identical_label_rows: int
    conflicting_label_groups: int
    conflicting_label_rows: int
    unique_predictor_groups: int
    unique_predictor_rows: int
    conflict_details: tuple[dict[str, object], ...]


def canonicalize_numeric_value(value: float | None) -> str:
    """Canonicalize a numeric predictor value for deterministic fingerprinting.

    Equivalent numeric representations (e.g. 10 and 10.0, -0.0 and 0.0) produce
    the exact same string representation; missing values map to '<MISSING>'.
    """
    if value is None:
        return MISSING_CANONICAL_TOKEN
    normalized = 0.0 if value == 0.0 else float(value)
    return repr(normalized)


def build_predictor_fingerprint(
    feature_names: tuple[str, ...],
    features: tuple[float | None, ...],
) -> str:
    """Compute SHA-256 fingerprint over ordered predictor values only.

    Excludes target labels, row IDs, source filenames, and project metadata.
    """
    payload = [
        [name, canonicalize_numeric_value(val)]
        for name, val in zip(feature_names, features, strict=True)
    ]
    encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_exact_row_fingerprint(predictor_fingerprint: str, target: int) -> str:
    """Compute SHA-256 fingerprint over predictor fingerprint plus normalized target."""
    encoded = f"{predictor_fingerprint}|target={target}".encode()
    return hashlib.sha256(encoded).hexdigest()


def make_group_id(dataset_id: str, predictor_fingerprint: str) -> str:
    """Build a stable group identifier for Phase 04 group-aware splitting."""
    return f"{dataset_id.lower()}:grp:{predictor_fingerprint[:16]}"


def analyze_duplicates_and_conflicts(
    dataset_id: str,
    feature_names: tuple[str, ...],
    rows: tuple[ValidatedRow, ...],
) -> tuple[tuple[FingerprintedRow, ...], DuplicateConflictSummary]:
    """Group observations by predictor vector and classify duplicates and conflicts.

    Conflicting-label observations are kept together and never voted away.
    """
    fingerprinted: list[FingerprintedRow] = []
    by_predictor: dict[str, list[FingerprintedRow]] = defaultdict(list)
    by_exact: dict[str, list[FingerprintedRow]] = defaultdict(list)

    for row in rows:
        pred_fp = build_predictor_fingerprint(feature_names, row.features)
        exact_fp = build_exact_row_fingerprint(pred_fp, row.target)
        grp_id = make_group_id(dataset_id, pred_fp)
        fp_row = FingerprintedRow(
            source_row_index=row.source_row_index,
            row_id=row.row_id,
            target=row.target,
            predictor_fingerprint=pred_fp,
            exact_row_fingerprint=exact_fp,
            group_id=grp_id,
        )
        fingerprinted.append(fp_row)
        by_predictor[pred_fp].append(fp_row)
        by_exact[exact_fp].append(fp_row)

    exact_dup_groups = 0
    exact_dup_extra_rows = 0
    exact_dup_total_rows = 0
    for grp in by_exact.values():
        if len(grp) > 1:
            exact_dup_groups += 1
            exact_dup_extra_rows += len(grp) - 1
            exact_dup_total_rows += len(grp)

    identical_same_label_groups = 0
    identical_same_label_rows = 0
    conflicting_groups = 0
    conflicting_rows = 0
    unique_groups = 0
    unique_rows = 0
    conflict_details: list[dict[str, object]] = []

    for pred_fp, grp in sorted(by_predictor.items()):
        targets = {r.target for r in grp}
        if len(grp) == 1:
            unique_groups += 1
            unique_rows += 1
        elif len(targets) == 1:
            identical_same_label_groups += 1
            identical_same_label_rows += len(grp)
        else:
            conflicting_groups += 1
            conflicting_rows += len(grp)
            pos = sum(1 for r in grp if r.target == 1)
            neg = sum(1 for r in grp if r.target == 0)
            conflict_details.append(
                {
                    "group_id": grp[0].group_id,
                    "predictor_fingerprint": pred_fp,
                    "total_rows": len(grp),
                    "positive_count": pos,
                    "negative_count": neg,
                    "row_ids": [r.row_id for r in grp],
                }
            )

    summary = DuplicateConflictSummary(
        total_valid_observations=len(fingerprinted),
        distinct_predictor_vectors=len(by_predictor),
        exact_duplicate_groups=exact_dup_groups,
        exact_duplicate_extra_rows=exact_dup_extra_rows,
        exact_duplicate_total_rows=exact_dup_total_rows,
        identical_predictor_identical_label_groups=identical_same_label_groups,
        identical_predictor_identical_label_rows=identical_same_label_rows,
        conflicting_label_groups=conflicting_groups,
        conflicting_label_rows=conflicting_rows,
        unique_predictor_groups=unique_groups,
        unique_predictor_rows=unique_rows,
        conflict_details=tuple(conflict_details),
    )
    return tuple(fingerprinted), summary
