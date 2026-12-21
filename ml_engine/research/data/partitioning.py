"""Leakage-safe group-aware partitioning and feasibility auditing for Phase 04."""

from __future__ import annotations

import csv
import json
import subprocess
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from ml_engine.research.data.acquisition import verify_dataset
from ml_engine.research.data.fingerprints import (
    FingerprintedRow,
    analyze_duplicates_and_conflicts,
)
from ml_engine.research.data.loaders import parse_arff
from ml_engine.research.data.provenance import ResearchPaths, compute_sha256
from ml_engine.research.data.registry import get_dataset_spec
from ml_engine.research.data.validation import validate_dataset_rows

PARTITION_SCHEMA_VERSION = "research-partition-v1.0"


def default_protocol_path(paths: ResearchPaths) -> Path:
    return paths.configs_dir / "protocol_v1.json"


def load_protocol(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Protocol file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"Invalid protocol JSON in {path}")
    return data


def _git_revision(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return out.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _summarize_subset(rows: list[FingerprintedRow]) -> dict[str, Any]:
    by_group: dict[str, list[int]] = defaultdict(list)
    pos = 0
    neg = 0
    for r in rows:
        by_group[r.group_id].append(r.target)
        if r.target == 1:
            pos += 1
        else:
            neg += 1

    pure_pos_groups = 0
    pure_neg_groups = 0
    conflict_groups = 0
    conflict_obs = 0
    for targets in by_group.values():
        tset = set(targets)
        if len(tset) > 1:
            conflict_groups += 1
            conflict_obs += len(targets)
        elif 1 in tset:
            pure_pos_groups += 1
        else:
            pure_neg_groups += 1

    total = len(rows)
    return {
        "observations": total,
        "distinct_groups": len(by_group),
        "defective_observations": pos,
        "non_defective_observations": neg,
        "defect_prevalence": round(pos / total, 6) if total else 0.0,
        "pure_defective_groups": pure_pos_groups,
        "pure_non_defective_groups": pure_neg_groups,
        "conflicting_label_groups": conflict_groups,
        "conflicting_label_observations": conflict_obs,
    }


def _assert_group_disjoint(
    rows_a: list[FingerprintedRow],
    rows_b: list[FingerprintedRow],
    label: str,
) -> None:
    groups_a = {r.group_id for r in rows_a}
    groups_b = {r.group_id for r in rows_b}
    overlap = groups_a & groups_b
    if overlap:
        raise AssertionError(
            f"Group leakage detected in {label}: {len(overlap)} overlapping group_ids"
        )


def _select_primary_split(
    rows: list[FingerprintedRow],
    seed: int,
    n_splits: int = 5,
    holdout_fold_index: int = 0,
) -> tuple[list[FingerprintedRow], list[FingerprintedRow]]:
    y = np.asarray([r.target for r in rows], dtype=np.int64)
    groups = np.asarray([r.group_id for r in rows])
    x_dummy = np.zeros((len(rows), 1), dtype=np.float64)

    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = list(splitter.split(x_dummy, y, groups))
    if holdout_fold_index < 0 or holdout_fold_index >= len(splits):
        raise ValueError(f"Invalid holdout_fold_index {holdout_fold_index}")

    dev_idx, holdout_idx = splits[holdout_fold_index]
    dev_rows = [rows[i] for i in dev_idx]
    holdout_rows = [rows[i] for i in holdout_idx]

    dev_classes = {r.target for r in dev_rows}
    holdout_classes = {r.target for r in holdout_rows}
    if dev_classes != {0, 1} or holdout_classes != {0, 1}:
        raise ValueError(
            f"Infeasible primary group split: dev_classes={dev_classes}, holdout_classes={holdout_classes}"
        )

    _assert_group_disjoint(dev_rows, holdout_rows, "primary_split(dev vs holdout)")
    if len(dev_rows) + len(holdout_rows) != len(rows):
        raise AssertionError("Primary split lost or duplicated observations")
    return dev_rows, holdout_rows


def _build_dev_group_cv(
    dev_rows: list[FingerprintedRow],
    seed: int,
    candidate_splits: tuple[int, ...] = (10, 5, 3),
) -> tuple[int, str, list[tuple[list[int], list[int]]]]:
    y = np.asarray([r.target for r in dev_rows], dtype=np.int64)
    groups = np.asarray([r.group_id for r in dev_rows])
    x_dummy = np.zeros((len(dev_rows), 1), dtype=np.float64)
    distinct_groups = len(set(groups.tolist()))

    reasons: list[str] = []
    for k in candidate_splits:
        if distinct_groups < k:
            reasons.append(f"k={k} skipped (distinct_groups={distinct_groups} < {k})")
            continue
        splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
        folds = [(tr.tolist(), va.tolist()) for tr, va in splitter.split(x_dummy, y, groups)]
        valid = True
        for fold_idx, (tr_idx, va_idx) in enumerate(folds):
            if not tr_idx or not va_idx:
                reasons.append(f"k={k} fold {fold_idx} empty")
                valid = False
                break
            tr_classes = {dev_rows[i].target for i in tr_idx}
            va_classes = {dev_rows[i].target for i in va_idx}
            if tr_classes != {0, 1} or va_classes != {0, 1}:
                reasons.append(f"k={k} fold {fold_idx} missing class")
                valid = False
                break
            _assert_group_disjoint(
                [dev_rows[i] for i in tr_idx],
                [dev_rows[i] for i in va_idx],
                f"group_cv(k={k}, fold={fold_idx})",
            )
        if valid:
            val_seen = [i for _, va_idx in folds for i in va_idx]
            if len(val_seen) != len(dev_rows) or len(set(val_seen)) != len(dev_rows):
                raise AssertionError("Development CV validation coverage mismatch")
            reduction_reason = "none" if k == candidate_splits[0] else "; ".join(reasons)
            return k, reduction_reason, folds

    raise ValueError(f"No feasible group-aware CV fold count found: {'; '.join(reasons)}")


def _build_conventional_cv_comparator(
    dev_rows: list[FingerprintedRow],
    n_splits: int,
    seed: int,
) -> tuple[list[tuple[list[int], list[int]]], dict[str, Any]]:
    y = np.asarray([r.target for r in dev_rows], dtype=np.int64)
    x_dummy = np.zeros((len(dev_rows), 1), dtype=np.float64)
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = [(tr.tolist(), va.tolist()) for tr, va in splitter.split(x_dummy, y)]

    group_to_val_folds: dict[str, set[int]] = defaultdict(set)
    group_obs_counts: dict[str, int] = defaultdict(int)
    for fold_idx, (_, va_idx) in enumerate(folds):
        for idx in va_idx:
            gid = dev_rows[idx].group_id
            group_to_val_folds[gid].add(fold_idx)
            group_obs_counts[gid] += 1

    leaking_groups = [gid for gid, fset in group_to_val_folds.items() if len(fset) > 1]
    leaking_obs = sum(group_obs_counts[gid] for gid in leaking_groups)
    repeated_groups = [gid for gid, cnt in group_obs_counts.items() if cnt > 1]
    repeated_obs = sum(group_obs_counts[gid] for gid in repeated_groups)

    per_fold_overlap: list[dict[str, Any]] = []
    for fold_idx, (tr_idx, va_idx) in enumerate(folds):
        tr_groups = {dev_rows[i].group_id for i in tr_idx}
        va_groups = {dev_rows[i].group_id for i in va_idx}
        overlap_groups = tr_groups & va_groups
        va_leaking_rows = sum(1 for i in va_idx if dev_rows[i].group_id in overlap_groups)
        per_fold_overlap.append(
            {
                "fold": fold_idx,
                "overlapping_groups": len(overlap_groups),
                "val_rows_in_overlapping_groups": va_leaking_rows,
                "val_total_rows": len(va_idx),
            }
        )

    audit = {
        "total_dev_observations": len(dev_rows),
        "total_dev_distinct_groups": len(group_to_val_folds),
        "repeated_predictor_groups_in_dev": len(repeated_groups),
        "repeated_predictor_obs_in_dev": repeated_obs,
        "leaking_groups_crossing_folds": len(leaking_groups),
        "leaking_observations_in_crossing_groups": leaking_obs,
        "pct_repeated_groups_leaking": round(
            (len(leaking_groups) / len(repeated_groups)) * 100.0, 2
        )
        if repeated_groups
        else 0.0,
        "pct_dev_obs_in_leaking_groups": round((leaking_obs / len(dev_rows)) * 100.0, 2)
        if dev_rows
        else 0.0,
        "per_fold_overlap": per_fold_overlap,
    }
    return folds, audit


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return compute_sha256(path.read_bytes())


def prepare_dataset_partitions(
    dataset_id: str,
    seed: int = 42,
    paths: ResearchPaths | None = None,
    protocol_path: Path | None = None,
    verify_upstream_md5: bool = True,
) -> dict[str, Any]:
    """Create and audit leakage-safe primary and CV partitions for one dataset."""
    resolved_paths = paths or ResearchPaths.default()
    resolved_protocol_path = protocol_path or default_protocol_path(resolved_paths)
    protocol = load_protocol(resolved_protocol_path)
    proto_sha256 = compute_sha256(resolved_protocol_path.read_bytes())

    spec = get_dataset_spec(dataset_id)
    verification = verify_dataset(
        spec.dataset_id,
        paths=resolved_paths,
        verify_upstream_md5=verify_upstream_md5,
    )
    arff = parse_arff(
        verification.raw_file_path.read_bytes(),
        source_name=str(verification.raw_file_path),
    )
    validation = validate_dataset_rows(arff, spec)
    fp_rows_tuple, _ = analyze_duplicates_and_conflicts(
        spec.dataset_id,
        validation.feature_names,
        validation.valid_rows,
    )
    fp_rows = list(fp_rows_tuple)

    dev_rows, holdout_rows = _select_primary_split(
        fp_rows,
        seed=seed,
        n_splits=int(protocol["primary_split"]["n_splits"]),
        holdout_fold_index=int(protocol["primary_split"]["holdout_fold_index"]),
    )

    cv_k, cv_reduction_reason, group_cv_folds = _build_dev_group_cv(
        dev_rows,
        seed=seed,
        candidate_splits=(10, 5, 3),
    )
    conv_cv_folds, conv_overlap_audit = _build_conventional_cv_comparator(
        dev_rows,
        n_splits=cv_k,
        seed=seed,
    )

    # Map row_id -> fold for deterministic export
    row_to_group_fold: dict[str, int] = {}
    group_fold_summaries: list[dict[str, Any]] = []
    for fold_idx, (_, va_idx) in enumerate(group_cv_folds):
        val_subset = [dev_rows[i] for i in va_idx]
        for r in val_subset:
            row_to_group_fold[r.row_id] = fold_idx
        summary = _summarize_subset(val_subset)
        summary["fold"] = fold_idx
        group_fold_summaries.append(summary)

    row_to_conv_fold: dict[str, int] = {}
    conv_fold_summaries: list[dict[str, Any]] = []
    for fold_idx, (_, va_idx) in enumerate(conv_cv_folds):
        val_subset = [dev_rows[i] for i in va_idx]
        for r in val_subset:
            row_to_conv_fold[r.row_id] = fold_idx
        summary = _summarize_subset(val_subset)
        summary["fold"] = fold_idx
        conv_fold_summaries.append(summary)

    part_dir = resolved_paths.interim_dataset_dir(spec.dataset_id) / "partitions"
    holdout_ids = {r.row_id for r in holdout_rows}

    primary_csv_rows = [
        {
            "row_id": r.row_id,
            "source_row_index": r.source_row_index,
            "group_id": r.group_id,
            "partition": "final_holdout_LOCKED" if r.row_id in holdout_ids else "development",
        }
        for r in fp_rows
    ]
    primary_sha = _write_csv(
        part_dir / "primary_split.csv",
        primary_csv_rows,
        ["row_id", "source_row_index", "group_id", "partition"],
    )

    group_cv_csv_rows = [
        {
            "row_id": r.row_id,
            "source_row_index": r.source_row_index,
            "group_id": r.group_id,
            "fold": row_to_group_fold[r.row_id],
        }
        for r in dev_rows
    ]
    group_cv_sha = _write_csv(
        part_dir / "dev_group_cv_folds.csv",
        group_cv_csv_rows,
        ["row_id", "source_row_index", "group_id", "fold"],
    )

    conv_cv_csv_rows = [
        {
            "row_id": r.row_id,
            "source_row_index": r.source_row_index,
            "group_id": r.group_id,
            "fold": row_to_conv_fold[r.row_id],
        }
        for r in dev_rows
    ]
    conv_cv_sha = _write_csv(
        part_dir / "dev_conventional_cv_folds.csv",
        conv_cv_csv_rows,
        ["row_id", "source_row_index", "group_id", "fold"],
    )

    overall_summary = _summarize_subset(fp_rows)
    dev_summary = _summarize_subset(dev_rows)
    holdout_summary = _summarize_subset(holdout_rows)
    total_obs = overall_summary["observations"]

    manifest: dict[str, Any] = {
        "schema_version": PARTITION_SCHEMA_VERSION,
        "dataset_id": spec.dataset_id,
        "openml_id": spec.openml_id,
        "dataset_version": spec.dataset_version,
        "dataset_sha256": verification.local_sha256,
        "protocol_version": protocol["protocol_version"],
        "protocol_sha256": proto_sha256,
        "code_revision": _git_revision(resolved_paths.root.parent),
        "generated_at": datetime.now(UTC).isoformat(),
        "seed": seed,
        "feature_allowlist": list(validation.feature_names),
        "holdout_status": "LOCKED_UNTIL_PHASE_11",
        "primary_split": {
            "algorithm": "StratifiedGroupKFold(n_splits=5, shuffle=True)",
            "holdout_fold_index": int(protocol["primary_split"]["holdout_fold_index"]),
            "actual_proportions": {
                "development_pct": round((dev_summary["observations"] / total_obs) * 100.0, 2),
                "holdout_pct": round((holdout_summary["observations"] / total_obs) * 100.0, 2),
            },
            "overall": overall_summary,
            "development": dev_summary,
            "final_holdout_LOCKED": holdout_summary,
            "group_overlap_between_dev_and_holdout": 0,
        },
        "development_group_cv": {
            "algorithm": f"StratifiedGroupKFold(n_splits={cv_k}, shuffle=True)",
            "requested_n_splits": 10,
            "actual_n_splits": cv_k,
            "reduction_reason": cv_reduction_reason,
            "group_overlap_across_folds": 0,
            "folds": group_fold_summaries,
        },
        "conventional_stratified_cv_comparator": {
            "algorithm": f"StratifiedKFold(n_splits={cv_k}, shuffle=True)",
            "purpose": "RQ5_duplicate_leakage_comparison_only",
            "overlap_audit": conv_overlap_audit,
            "folds": conv_fold_summaries,
        },
        "artifacts": {
            "primary_split_csv": {
                "relative_path": f"research/data/interim/{spec.dataset_id}/partitions/primary_split.csv",
                "sha256": primary_sha,
            },
            "dev_group_cv_folds_csv": {
                "relative_path": f"research/data/interim/{spec.dataset_id}/partitions/dev_group_cv_folds.csv",
                "sha256": group_cv_sha,
            },
            "dev_conventional_cv_folds_csv": {
                "relative_path": f"research/data/interim/{spec.dataset_id}/partitions/dev_conventional_cv_folds.csv",
                "sha256": conv_cv_sha,
            },
        },
    }

    manifest_path = resolved_paths.manifests_dir / f"{spec.dataset_id}.partition.manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
