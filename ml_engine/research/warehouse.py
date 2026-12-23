"""Phase 09 atomic SQLite analytical warehouse ingestion, verification, and safe rebuild."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import sqlite3
import subprocess
import uuid
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml_engine.research.data.acquisition import verify_dataset
from ml_engine.research.data.loaders import parse_arff
from ml_engine.research.data.provenance import ResearchPaths, compute_sha256
from ml_engine.research.data.registry import get_dataset_spec
from ml_engine.research.data.validation import (
    normalize_target_label,
    validate_arff_schema,
)
from ml_engine.research.effort import evaluate_prefix_budget, rank_policy_rows
from ml_engine.research.models import MODEL_SPECS
from ml_engine.research.warehouse_schema import WAREHOUSE_DDL, WAREHOUSE_SCHEMA_VERSION

ALLOWED_PHASE05_ARTIFACTS = frozenset(
    {
        "candidate_selection.json",
        "confusion_matrices.csv",
        "curves.json",
        "error_analysis.json",
        "fold_metrics.csv",
        "leakage_subgroups.csv",
        "model_summary.csv",
        "oof_predictions.csv",
        "protocol_comparison.csv",
        "timing_summary.csv",
    }
)

ALLOWED_PHASE06_ARTIFACTS = frozenset(
    {
        "bin_definitions.csv",
        "itemset_parity.csv",
        "rule_stability.csv",
        "rules_fold_evaluation.csv",
        "runtime_summary.csv",
        "shortlist.json",
    }
)

ALLOWED_PHASE07_ARTIFACTS = frozenset(
    {
        "effort_fold_results.csv",
        "effort_summary.csv",
        "exclusions.json",
        "random_fold_curve_details.csv",
        "recall_vs_loc_curve.csv",
        "shap_fold_importance.csv",
        "shap_global_importance.csv",
        "shap_local_examples.json",
    }
)

EXPECTED_STAGE_SCHEMAS = {
    "phase05": "research-experiment-v1.0",
    "phase06": "research-rules-run-v1.0",
    "phase07": "research-effort-shap-v1.0",
}

CORE_WAREHOUSE_TABLES = frozenset(
    {
        "schema_metadata",
        "dim_collections",
        "dim_component_runs",
        "dim_datasets",
        "dim_dev_observations",
        "fact_oof_predictions",
        "fact_model_fold_metrics",
        "fact_effort_curves",
    }
)


def default_warehouse_db_path(paths: ResearchPaths | None = None) -> Path:
    resolved = paths or ResearchPaths.default()
    return resolved.root / "warehouse" / "research_warehouse.sqlite3"


def default_safe_rebuild_db_path(paths: ResearchPaths | None = None) -> Path:
    resolved = paths or ResearchPaths.default()
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return resolved.root / "warehouse" / f"research_warehouse.rebuild.{stamp}.{uuid.uuid4().hex[:6]}.sqlite3"


def _safe_float(val: Any) -> float | None:
    if val is None or val == "" or (isinstance(val, float) and math.isnan(val)):
        return None
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Non-finite numeric value encountered: {val}")
    return f


def _req_float(val: Any, col: str) -> float:
    f = _safe_float(val)
    if f is None:
        raise ValueError(f"Missing required numeric value in column '{col}'")
    return f


def _safe_str(val: Any) -> str | None:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return None
    s = str(val)
    return None if s == "" else s


def _as_bool_int(val: Any) -> int:
    if isinstance(val, bool):
        return 1 if val else 0
    s = str(val).strip().lower()
    if s in {"true", "1", "yes"}:
        return 1
    if s in {"false", "0", "no"}:
        return 0
    raise ValueError(f"Invalid boolean value: {val}")


def _resolve_within_run(run_dir: Path, rel_path: str) -> Path:
    candidate = (run_dir / rel_path).resolve()
    root_res = run_dir.resolve()
    if not candidate.is_relative_to(root_res):
        raise ValueError(f"Artifact path escapes run directory: {rel_path}")
    if not candidate.is_file():
        raise FileNotFoundError(f"Declared artifact missing: {candidate}")
    return candidate


def _verify_manifest_artifacts(
    run_dir: Path,
    declared: dict[str, str],
    expected_keys: frozenset[str],
    stage: str,
) -> dict[str, tuple[Path, str, bytes]]:
    actual_keys = frozenset(declared.keys())
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        raise ValueError(f"{stage} artifact set mismatch: missing={missing}, extra={extra}")
    verified: dict[str, tuple[Path, str, bytes]] = {}
    for rel, expected_sha in sorted(declared.items()):
        fpath = _resolve_within_run(run_dir, rel)
        raw = fpath.read_bytes()
        actual_sha = compute_sha256(raw)
        if actual_sha != expected_sha:
            raise ValueError(f"{stage} checksum mismatch for {rel}: {actual_sha} != {expected_sha}")
        verified[rel] = (fpath, actual_sha, raw)
    return verified


def _expected_phase08_artifacts(datasets: list[str]) -> frozenset[str]:
    keys = {
        "tables/kmeans_per_fit.csv",
        "tables/kmeans_by_k.csv",
        "tables/dbscan_grid.csv",
        "tables/kmeans_cluster_profiles.csv",
        "tables/dbscan_cluster_profiles.csv",
    }
    for ds_id in datasets:
        keys.update(
            {
                f"{ds_id}_preprocessing.json",
                f"tables/{ds_id}_memberships.csv",
                f"tables/{ds_id}_pca_coords.csv",
                f"tables/{ds_id}_k_distances.csv",
            }
        )
    return frozenset(keys)


def _git_lf_sha256(repo_root: Path, file_path: Path) -> str | None:
    """Compute the SHA-256 of Git's LF-normalized blob if tracked in a Git checkout."""
    try:
        rel = file_path.resolve().relative_to(repo_root.resolve()).as_posix()
        blob = subprocess.check_output(
            ["git", "show", f"HEAD:{rel}"],
            cwd=repo_root,
            stderr=subprocess.DEVNULL,
        )
        return compute_sha256(blob)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _verify_existing_warehouse_identity(db_path: Path) -> None:
    """Ensure an existing SQLite target is a compatible Phase 09 warehouse before writing."""
    try:
        conn = sqlite3.connect(f"file:{db_path.resolve().as_posix()}?mode=ro", uri=True)
    except sqlite3.Error as exc:
        raise ValueError(f"Target file '{db_path}' is not a valid SQLite warehouse: {exc}") from exc
    try:
        tables = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_schema WHERE type='table'"
            ).fetchall()
        }
        if not CORE_WAREHOUSE_TABLES.issubset(tables):
            missing = sorted(CORE_WAREHOUSE_TABLES - tables)
            raise ValueError(
                f"Refusing to modify non-warehouse SQLite database '{db_path}' (missing tables: {missing})"
            )
        rows = conn.execute("SELECT schema_version FROM schema_metadata").fetchall()
        if len(rows) != 1 or rows[0][0] != WAREHOUSE_SCHEMA_VERSION:
            raise ValueError(
                f"Incompatible warehouse schema_metadata in '{db_path}': {rows}"
            )
    except sqlite3.Error as exc:
        raise ValueError(f"Refusing to modify incompatible SQLite file '{db_path}': {exc}") from exc
    finally:
        conn.close()


COLLECTION_SCOPED_TABLES: tuple[tuple[str, str], ...] = (
    ("dim_component_runs", "stage"),
    ("dim_artifact_digests", "stage, relative_path"),
    ("dim_datasets", "dataset_id"),
    ("dim_protocols", "protocol_id"),
    ("dim_dev_observations", "dataset_id, row_id"),
    ("dim_models", "model_id"),
    ("dim_policies", "policy_id"),
    ("fact_oof_predictions", "run_id, dataset_id, protocol_id, model_id, row_id"),
    ("fact_model_fold_metrics", "run_id, dataset_id, protocol_id, model_id, fold"),
    ("fact_model_summaries", "run_id, dataset_id, protocol_id, model_id"),
    ("fact_protocol_comparison", "run_id, dataset_id, model_id"),
    ("fact_leakage_subgroups", "run_id, dataset_id, model_id, subgroup"),
    ("fact_classification_curves", "run_id, dataset_id, protocol_id, model_id, curve_type, point_index"),
    ("fact_rule_bins", "run_id, dataset_id, fold, feature_name"),
    ("fact_itemset_parity", "run_id, dataset_id, fold"),
    ("fact_rule_runtime", "run_id, dataset_id, fold"),
    ("fact_rules_fold_evaluation", "run_id, dataset_id, fold, exact_rule_id"),
    ("fact_rule_stability", "run_id, dataset_id, pattern_id"),
    ("fact_rule_shortlist", "run_id, dataset_id, shortlist_rank"),
    ("fact_effort_fold_results", "run_id, dataset_id, fold, policy"),
    ("fact_effort_summaries", "run_id, dataset_id, policy"),
    ("fact_effort_curves", "run_id, dataset_id, policy, loc_fraction"),
    ("fact_random_fold_curve_details", "run_id, dataset_id, fold, loc_fraction"),
    ("fact_shap_fold_importance", "run_id, dataset_id, fold, feature_name"),
    ("fact_shap_global_importance", "run_id, dataset_id, feature_name"),
    ("fact_shap_local_examples", "run_id, dataset_id, example_role"),
    ("fact_kmeans_per_fit", "run_id, dataset_id, k, seed"),
    ("fact_kmeans_by_k", "run_id, dataset_id, k"),
    ("fact_dbscan_grid", "run_id, dataset_id, min_samples, eps_percentile"),
    ("fact_cluster_memberships", "run_id, dataset_id, row_id"),
    ("fact_cluster_pca_coords", "run_id, dataset_id, row_id"),
    ("fact_cluster_profiles", "run_id, dataset_id, algorithm, method, cluster_id"),
)


def _compute_collection_integrity_from_sql(
    conn: sqlite3.Connection,
    collection_id: str,
) -> tuple[dict[str, int], str]:
    """Recompute deterministic row counts and logical content SHA-256 across all 32 collection tables."""
    counts: dict[str, int] = {}
    h = hashlib.sha256()
    for table_name, order_cols in COLLECTION_SCOPED_TABLES:
        sql = f"SELECT * FROM {table_name} WHERE collection_id = ? ORDER BY {order_cols}"
        rows = conn.execute(sql, (collection_id,)).fetchall()
        counts[table_name] = len(rows)
        h.update(table_name.encode("utf-8"))
        for row in rows:
            h.update(json.dumps(list(row), separators=(",", ":"), allow_nan=False).encode("utf-8"))
    return counts, h.hexdigest()


def _cleanup_sqlite_temp_files(tmp_db: Path) -> None:
    for suffix in ("", "-wal", "-shm", "-journal"):
        p = Path(str(tmp_db) + suffix)
        if p.exists():
            p.unlink()


def ingest_collection(
    collection_id: str,
    phase05_run_id: str,
    phase06_run_id: str,
    phase07_run_id: str,
    phase08_run_id: str | None = None,
    paths: ResearchPaths | None = None,
    db_path: Path | None = None,
    verify_upstream_md5: bool = True,
    description: str = "CodeSentinel AI development analytical collection",
    _inject_mid_tx_error: bool = False,
) -> dict[str, Any]:
    """Validate and atomically ingest a compatible Phase 05-08 development collection."""
    resolved = paths or ResearchPaths.default()
    target_db = db_path or default_warehouse_db_path(resolved)

    # 1. Load and validate all component manifests before opening any database write
    p05_dir = resolved.runs_dir / phase05_run_id
    p06_dir = resolved.runs_dir / phase06_run_id
    p07_dir = resolved.runs_dir / phase07_run_id

    m05_raw = (p05_dir / "experiment_manifest.json").read_bytes()
    m06_raw = (p06_dir / "rules_manifest.json").read_bytes()
    m07_raw = (p07_dir / "effort_manifest.json").read_bytes()
    m05 = json.loads(m05_raw.decode("utf-8"))
    m06 = json.loads(m06_raw.decode("utf-8"))
    m07 = json.loads(m07_raw.decode("utf-8"))

    for stage_lbl, man, exp_run in (
        ("phase05", m05, phase05_run_id),
        ("phase06", m06, phase06_run_id),
        ("phase07", m07, phase07_run_id),
    ):
        if man.get("schema_version") != EXPECTED_STAGE_SCHEMAS[stage_lbl]:
            raise ValueError(
                f"{stage_lbl} unsupported schema_version '{man.get('schema_version')}' "
                f"(expected '{EXPECTED_STAGE_SCHEMAS[stage_lbl]}')"
            )
        if man.get("status") != "completed":
            raise ValueError(f"{stage_lbl} run '{exp_run}' status is not 'completed'")
        if man.get("run_id") != exp_run:
            raise ValueError(f"{stage_lbl} manifest run_id mismatch: {man.get('run_id')} != {exp_run}")
        if man.get("holdout_status") != "LOCKED_UNTIL_PHASE_11":
            raise ValueError(f"{stage_lbl} holdout_status invalid: {man.get('holdout_status')}")

    if m07.get("source_oof_run_id") != phase05_run_id:
        raise ValueError(
            f"phase07 source_oof_run_id '{m07.get('source_oof_run_id')}' != '{phase05_run_id}'"
        )

    datasets = sorted(m05.get("datasets", {}).keys())
    if not datasets:
        raise ValueError("phase05 manifest lists no datasets")
    if sorted(m06.get("datasets", {}).keys()) != datasets or sorted(m07.get("datasets", {}).keys()) != datasets:
        raise ValueError("Dataset sets disagree across phase05, phase06, and phase07")

    v05 = _verify_manifest_artifacts(p05_dir, m05["artifacts"], ALLOWED_PHASE05_ARTIFACTS, "phase05")
    v06 = _verify_manifest_artifacts(p06_dir, m06["artifacts"], ALLOWED_PHASE06_ARTIFACTS, "phase06")
    v07 = _verify_manifest_artifacts(p07_dir, m07["artifacts"], ALLOWED_PHASE07_ARTIFACTS, "phase07")

    reused_shap = m07.get("reused_shap_from_run_id")
    if reused_shap:
        src_shap_dir = resolved.runs_dir / str(reused_shap)
        src_shap_man = json.loads((src_shap_dir / "effort_manifest.json").read_text(encoding="utf-8"))
        for shap_f in ("shap_fold_importance.csv", "shap_global_importance.csv", "shap_local_examples.json"):
            if v07[shap_f][1] != src_shap_man["artifacts"][shap_f]:
                raise ValueError(f"Reused SHAP checksum mismatch for {shap_f}")

    m08: dict[str, Any] | None = None
    m08_raw: bytes | None = None
    v08: dict[str, tuple[Path, str, bytes]] = {}
    if phase08_run_id is not None:
        p08_dir = resolved.runs_dir / phase08_run_id
        m08_raw = (p08_dir / "run_manifest.json").read_bytes()
        m08 = json.loads(m08_raw.decode("utf-8"))
        # Explicit legacy adapter for Phase 08 (uses 'phase': '08' + 'config_sha256', no 'schema_version')
        if "schema_version" in m08:
            raise ValueError(f"Unsupported phase08 schema_version: {m08.get('schema_version')}")
        if m08.get("phase") != "08" or m08.get("status") != "completed" or not m08.get("config_sha256"):
            raise ValueError("phase08 manifest must have phase='08', status='completed', and config_sha256")
        if m08.get("run_id") != phase08_run_id:
            raise ValueError(f"phase08 run_id mismatch: {m08.get('run_id')} != {phase08_run_id}")
        if sorted(m08.get("datasets", {}).keys()) != datasets:
            raise ValueError("phase08 datasets disagree with phase05-07")
        v08 = _verify_manifest_artifacts(
            p08_dir, m08["artifact_checksums"], _expected_phase08_artifacts(datasets), "phase08"
        )

    collection_identity = {
        "collection_id": collection_id,
        "phase05": {"run_id": phase05_run_id, "sha256": compute_sha256(m05_raw)},
        "phase06": {"run_id": phase06_run_id, "sha256": compute_sha256(m06_raw)},
        "phase07": {"run_id": phase07_run_id, "sha256": compute_sha256(m07_raw)},
        "phase08": (
            {"run_id": phase08_run_id, "sha256": compute_sha256(m08_raw)}
            if m08_raw is not None
            else None
        ),
    }
    collection_manifest_sha = compute_sha256(
        json.dumps(collection_identity, sort_keys=True).encode("utf-8")
    )

    # 2. Load and verify partition bytes & development-only ARFF projection (never converting holdout features/labels!)
    ds_records: list[tuple[Any, ...]] = []
    dev_obs_records: list[tuple[Any, ...]] = []
    dev_ids_by_ds: dict[str, set[str]] = {}
    holdout_ids_by_ds: dict[str, set[str]] = {}
    dev_target_by_ds: dict[str, dict[str, int]] = {}
    dev_group_by_ds: dict[str, dict[str, str]] = {}
    gcv_by_ds: dict[str, dict[str, int]] = {}
    ccv_by_ds: dict[str, dict[str, int]] = {}
    dev_rows_for_effort: dict[str, list[dict[str, Any]]] = {}

    for ds_id in datasets:
        spec = get_dataset_spec(ds_id)
        ver = verify_dataset(ds_id, paths=resolved, verify_upstream_md5=verify_upstream_md5)

        part_manifest_path = resolved.manifests_dir / f"{ds_id}.partition.manifest.json"
        pm_bytes = part_manifest_path.read_bytes()
        pm = json.loads(pm_bytes.decode("utf-8"))
        if pm.get("protocol_sha256") != m05.get("protocol_sha256"):
            raise ValueError(
                f"{ds_id}: phase05 protocol_sha256 '{m05.get('protocol_sha256')}' "
                f"does not match partition manifest protocol_sha256 '{pm.get('protocol_sha256')}'"
            )
        proto_cfg = resolved.configs_dir / "protocol_v1.json"
        if proto_cfg.is_file():
            proto_file_sha = compute_sha256(proto_cfg.read_bytes())
            if pm.get("protocol_sha256") != proto_file_sha:
                raise ValueError(
                    f"{ds_id}: partition protocol_sha256 '{pm.get('protocol_sha256')}' "
                    f"does not match protocol_v1.json '{proto_file_sha}'"
                )
        ds_meta_05 = m05.get("datasets", {}).get(ds_id, {})
        if isinstance(ds_meta_05, dict) and ds_meta_05.get("dataset_sha256") and ds_meta_05["dataset_sha256"] != pm.get("dataset_sha256"):
            raise ValueError(f"{ds_id}: phase05 dataset_sha256 mismatch vs partition manifest")
        part_dir = resolved.interim_dataset_dir(ds_id) / "partitions"

        # Verify actual partition CSV hashes against partition manifest before parsing verified bytes
        part_bytes: dict[str, bytes] = {}
        for art_key, fname in (
            ("primary_split_csv", "primary_split.csv"),
            ("dev_group_cv_folds_csv", "dev_group_cv_folds.csv"),
            ("dev_conventional_cv_folds_csv", "dev_conventional_cv_folds.csv"),
        ):
            raw_csv = (part_dir / fname).read_bytes()
            expected_art = pm.get("artifacts", {}).get(art_key)
            if not expected_art:
                raise ValueError(f"{ds_id} partition manifest missing '{art_key}' artifact digest")
            actual_art_sha = compute_sha256(raw_csv)
            if actual_art_sha != expected_art.get("sha256"):
                raise ValueError(
                    f"{ds_id} partition artifact '{fname}' checksum mismatch: "
                    f"{actual_art_sha} != {expected_art.get('sha256')}"
                )
            part_bytes[art_key] = raw_csv

        primary_rows = list(csv.DictReader(io.StringIO(part_bytes["primary_split_csv"].decode("utf-8"))))
        gcv_rows = list(csv.DictReader(io.StringIO(part_bytes["dev_group_cv_folds_csv"].decode("utf-8"))))
        ccv_rows = list(csv.DictReader(io.StringIO(part_bytes["dev_conventional_cv_folds_csv"].decode("utf-8"))))

        if len({r["row_id"] for r in primary_rows}) != len(primary_rows):
            raise ValueError(f"{ds_id}: duplicate row_id in primary_split.csv")
        if len({r["row_id"] for r in gcv_rows}) != len(gcv_rows):
            raise ValueError(f"{ds_id}: duplicate row_id in dev_group_cv_folds.csv")
        if len({r["row_id"] for r in ccv_rows}) != len(ccv_rows):
            raise ValueError(f"{ds_id}: duplicate row_id in dev_conventional_cv_folds.csv")

        gcv_map = {r["row_id"]: int(r["fold"]) for r in gcv_rows}
        ccv_map = {r["row_id"]: int(r["fold"]) for r in ccv_rows}
        gcv_by_ds[ds_id] = gcv_map
        ccv_by_ds[ds_id] = ccv_map

        dev_ids = {r["row_id"] for r in primary_rows if r["partition"] == "development"}
        holdout_ids = {r["row_id"] for r in primary_rows if r["partition"] == "final_holdout_LOCKED"}
        if len(dev_ids) + len(holdout_ids) != len(primary_rows):
            raise ValueError(f"{ds_id}: unexpected partition label in primary_split.csv")
        if not dev_ids.isdisjoint(holdout_ids):
            raise ValueError(f"{ds_id}: development and holdout row_ids overlap")
        if set(gcv_map.keys()) != dev_ids or set(ccv_map.keys()) != dev_ids:
            raise ValueError(f"{ds_id}: CV fold assignments do not match development row_ids")

        dev_group_map = {r["row_id"]: r["group_id"] for r in primary_rows if r["partition"] == "development"}
        for r in gcv_rows:
            if r["group_id"] != dev_group_map[r["row_id"]]:
                raise ValueError(f"{ds_id}: group_id mismatch in dev_group_cv_folds for {r['row_id']}")
        for r in ccv_rows:
            if r["group_id"] != dev_group_map[r["row_id"]]:
                raise ValueError(f"{ds_id}: group_id mismatch in dev_conventional_cv_folds for {r['row_id']}")

        # Verify group separation across group_cv folds
        groups_by_fold: dict[int, set[str]] = defaultdict(set)
        for rid, fold_i in gcv_map.items():
            groups_by_fold[fold_i].add(dev_group_map[rid])
        seen_groups: set[str] = set()
        for fold_i in sorted(groups_by_fold):
            overlap = seen_groups & groups_by_fold[fold_i]
            if overlap:
                raise ValueError(f"{ds_id}: group_cv leakage detected for groups {sorted(overlap)[:3]}")
            seen_groups |= groups_by_fold[fold_i]

        # Parse ARFF schema and project ONLY development rows before converting targets or loc
        arff = parse_arff(ver.raw_file_path.read_bytes(), source_name=str(ver.raw_file_path))
        validate_arff_schema(arff, spec)
        attr_names = arff.attribute_names
        target_idx = attr_names.index(spec.expected_target_column)
        loc_idx = attr_names.index("loc")

        dev_target_map: dict[str, int] = {}
        dev_loc_map: dict[str, float] = {}
        for idx, raw_row in enumerate(arff.rows, start=1):
            rid = f"{spec.dataset_id}:v{spec.dataset_version}:row:{idx:06d}"
            if rid not in dev_ids:
                continue  # Never convert or expose locked holdout features/labels
            t_val = normalize_target_label(raw_row[target_idx])
            if t_val is None:
                raise ValueError(f"{ds_id}: missing target on development row {rid}")
            dev_target_map[rid] = int(t_val)
            dev_loc_map[rid] = float(raw_row[loc_idx])

        if set(dev_target_map.keys()) != dev_ids:
            raise ValueError(f"{ds_id}: missing development rows in ARFF source")

        dev_ids_by_ds[ds_id] = dev_ids
        holdout_ids_by_ds[ds_id] = holdout_ids
        dev_target_by_ds[ds_id] = dev_target_map
        dev_group_by_ds[ds_id] = dev_group_map

        dev_pos = sum(dev_target_map.values())
        dev_groups = set(dev_group_map.values())
        effort_list: list[dict[str, Any]] = []
        for pr in primary_rows:
            if pr["partition"] != "development":
                continue
            rid = pr["row_id"]
            dev_obs_records.append(
                (
                    collection_id,
                    ds_id,
                    rid,
                    dev_group_map[rid],
                    "development",
                    gcv_map[rid],
                    ccv_map[rid],
                    dev_target_map[rid],
                    dev_loc_map[rid],
                )
            )
            effort_list.append(
                {"row_id": rid, "target": dev_target_map[rid], "loc": dev_loc_map[rid]}
            )
        dev_rows_for_effort[ds_id] = effort_list

        audit_path = resolved.interim_dataset_dir(ds_id) / "audit_report.json"
        if audit_path.exists():
            audit = json.loads(audit_path.read_text(encoding="utf-8"))
            dup = audit["duplicate_and_conflict_analysis"]
            audit_missing: int | None = int(audit["schema_and_quality"]["total_missing_feature_cells"])
            audit_rep_rows: int | None = int(
                dup["identical_predictor_identical_label_rows"] + dup["conflicting_label_rows"]
            )
            audit_confl_groups: int | None = int(dup["conflicting_label_groups"])
            audit_reason: str | None = None
            valid_row_count = int(audit["observation_accounting"]["valid_labeled_observations"])
        else:
            audit_missing = None
            audit_rep_rows = None
            audit_confl_groups = None
            audit_reason = "audit_report_not_present"
            valid_row_count = len(primary_rows)

        ds_records.append(
            (
                collection_id,
                ds_id,
                spec.dataset_name,
                spec.openml_id,
                spec.dataset_version,
                pm["dataset_sha256"],
                len(arff.rows),
                valid_row_count,
                len(dev_ids),
                dev_pos,
                len(dev_groups),
                len(holdout_ids),
                _git_lf_sha256(resolved.root.parent, part_manifest_path),
                compute_sha256(pm_bytes),
                pm["protocol_sha256"],
                audit_missing,
                audit_rep_rows,
                audit_confl_groups,
                audit_reason,
            )
        )

    # 3. Parse all verified CSV/JSON bytes in memory (never re-reading mutable files!) and validate semantics
    oof_df = pd.read_csv(io.BytesIO(v05["oof_predictions.csv"][2]), float_precision="round_trip")
    fm_df = pd.read_csv(io.BytesIO(v05["fold_metrics.csv"][2]), float_precision="round_trip")
    ms_df = pd.read_csv(io.BytesIO(v05["model_summary.csv"][2]), float_precision="round_trip")
    pc_df = pd.read_csv(io.BytesIO(v05["protocol_comparison.csv"][2]), float_precision="round_trip")
    ls_df = pd.read_csv(io.BytesIO(v05["leakage_subgroups.csv"][2]), float_precision="round_trip")
    curves_json = json.loads(v05["curves.json"][2].decode("utf-8"))

    model_score_types = {ms.model_id: ms.score_type for ms in MODEL_SPECS}
    oof_records: list[tuple[Any, ...]] = []
    oof_confusion: dict[tuple[str, str, str, int], list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    oof_counts_by_combo: dict[tuple[str, str, str], int] = defaultdict(int)

    for _, r in oof_df.iterrows():
        ds_id = str(r["dataset_id"])
        proto_id = str(r["protocol_id"])
        model_id = str(r["model_id"])
        rid = str(r["row_id"])
        fold_val = int(r["fold"])
        grp_val = str(r["group_id"])
        true_t = int(r["true_target"])
        pred_t = int(r["pred_target"])
        score_t = str(r["score_type"])
        overlap_i = _as_bool_int(r["train_group_overlap"])

        if rid in holdout_ids_by_ds[ds_id] or rid not in dev_ids_by_ds[ds_id]:
            raise ValueError(f"OOF row_id '{rid}' violates development-only contract")
        exp_fold = gcv_by_ds[ds_id][rid] if proto_id == "group_cv" else ccv_by_ds[ds_id][rid]
        if fold_val != exp_fold:
            raise ValueError(f"OOF fold mismatch for {ds_id}/{proto_id}/{rid}: {fold_val} != {exp_fold}")
        if grp_val != dev_group_by_ds[ds_id][rid]:
            raise ValueError(f"OOF group_id mismatch for {ds_id}/{rid}: {grp_val}")
        if true_t != dev_target_by_ds[ds_id][rid]:
            raise ValueError(f"OOF true_target mismatch for {ds_id}/{rid}: {true_t}")
        if model_id in model_score_types and score_t != model_score_types[model_id]:
            raise ValueError(f"OOF score_type mismatch for {model_id}: {score_t}")
        if proto_id == "group_cv" and overlap_i != 0:
            raise ValueError(f"OOF train_group_overlap=1 under group_cv for {ds_id}/{rid}")

        if true_t == 1 and pred_t == 1:
            oof_confusion[(ds_id, proto_id, model_id, fold_val)][0] += 1  # tp
        elif true_t == 0 and pred_t == 1:
            oof_confusion[(ds_id, proto_id, model_id, fold_val)][1] += 1  # fp
        elif true_t == 0 and pred_t == 0:
            oof_confusion[(ds_id, proto_id, model_id, fold_val)][2] += 1  # tn
        else:
            oof_confusion[(ds_id, proto_id, model_id, fold_val)][3] += 1  # fn
        oof_counts_by_combo[(ds_id, proto_id, model_id)] += 1

        oof_records.append(
            (
                collection_id,
                phase05_run_id,
                ds_id,
                proto_id,
                model_id,
                rid,
                fold_val,
                grp_val,
                true_t,
                pred_t,
                _req_float(r["positive_score"], "positive_score"),
                score_t,
                overlap_i,
            )
        )

    for _, sr in ms_df.iterrows():
        key = (str(sr["dataset_id"]), str(sr["protocol_id"]), str(sr["model_id"]))
        exp_n = len(dev_ids_by_ds[key[0]])
        if oof_counts_by_combo[key] != exp_n:
            raise ValueError(
                f"Incomplete OOF coverage for {key}: {oof_counts_by_combo[key]} != {exp_n}"
            )

    fold_metric_records: list[tuple[Any, ...]] = []
    for _, r in fm_df.iterrows():
        ckey = (str(r["dataset_id"]), str(r["protocol_id"]), str(r["model_id"]), int(r["fold"]))
        tp, fp, tn, fn = int(r["tp"]), int(r["fp"]), int(r["tn"]), int(r["fn"])
        if [tp, fp, tn, fn] != oof_confusion[ckey]:
            raise ValueError(f"Fold confusion mismatch for {ckey}: {[tp, fp, tn, fn]} != {oof_confusion[ckey]}")
        fold_metric_records.append(
            (
                collection_id,
                phase05_run_id,
                ckey[0],
                ckey[1],
                ckey[2],
                ckey[3],
                int(r["train_obs"]),
                int(r["val_obs"]),
                int(r["train_groups"]),
                int(r["val_groups"]),
                int(r["shared_groups"]),
                int(r["train_positives"]),
                int(r["val_positives"]),
                int(r["feature_count_after_prep"]),
                _req_float(r["fit_time_s"], "fit_time_s"),
                _req_float(r["pred_time_s"], "pred_time_s"),
                int(r["n_samples"]),
                int(r["positive_count"]),
                int(r["negative_count"]),
                _req_float(r["positive_prevalence"], "positive_prevalence"),
                tp,
                fp,
                tn,
                fn,
                _req_float(r["average_precision"], "average_precision"),
                _safe_float(r["roc_auc"]),
                _req_float(r["accuracy"], "accuracy"),
                _req_float(r["balanced_accuracy"], "balanced_accuracy"),
                _req_float(r["precision"], "precision"),
                _req_float(r["recall"], "recall"),
                _req_float(r["f1"], "f1"),
                _req_float(r["mcc"], "mcc"),
            )
        )

    # Pre-publication verification of ALL 101 effort budgets (deterministic AND random!)
    curve_df = pd.read_csv(io.BytesIO(v07["recall_vs_loc_curve.csv"][2]), float_precision="round_trip")
    rand_df = pd.read_csv(io.BytesIO(v07["random_fold_curve_details.csv"][2]), float_precision="round_trip")
    es_df = pd.read_csv(io.BytesIO(v07["effort_summary.csv"][2]), float_precision="round_trip")
    oof_rf = oof_df[(oof_df["protocol_id"] == "group_cv") & (oof_df["model_id"] == "M5_RandomForest")]

    for ds_id in datasets:
        ds_oof = oof_rf[oof_rf["dataset_id"] == ds_id]
        score_map = dict(zip(ds_oof["row_id"], ds_oof["positive_score"], strict=True))
        gcv = gcv_by_ds[ds_id]
        fold_ids = sorted(set(gcv.values()))
        for pol in ("rf_score_per_loc", "rf_raw_score", "smallest_first", "largest_first"):
            fold_curves: list[list[float]] = []
            for f_idx in fold_ids:
                f_rows = [
                    {**r, "rf_score": float(score_map[r["row_id"]])}
                    for r in dev_rows_for_effort[ds_id]
                    if gcv[r["row_id"]] == f_idx and r["loc"] > 0.0
                ]
                tot_loc = sum(r["loc"] for r in f_rows)
                tot_pos = sum(r["target"] for r in f_rows)
                ordered = rank_policy_rows(f_rows, pol)
                fold_curves.append(
                    [
                        float(evaluate_prefix_budget(ordered, (g / 100.0) * tot_loc, tot_pos)["recall_at_budget"] or 0.0)
                        for g in range(101)
                    ]
                )
            sub_c = curve_df[(curve_df["dataset_id"] == ds_id) & (curve_df["policy"] == pol)].sort_values("loc_fraction")
            if len(sub_c) != 101:
                raise ValueError(f"Expected 101 curve rows for {ds_id}/{pol}, got {len(sub_c)}")
            for g in range(101):
                vals = np.asarray([fc[g] for fc in fold_curves], dtype=np.float64)
                exp_mean = float(np.mean(vals))
                exp_std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                act_mean = _req_float(sub_c.iloc[g]["mean_recall"], "mean_recall")
                act_std = _req_float(sub_c.iloc[g]["std_recall"], "std_recall")
                if abs(exp_mean - act_mean) > 1e-5 or abs(exp_std - act_std) > 1e-5:
                    raise ValueError(
                        f"Pre-pub effort check failed for {ds_id}/{pol}@{g}%: "
                        f"mean {exp_mean} vs {act_mean}, std {exp_std} vs {act_std}"
                    )

        # Verify random_baseline curve means and SDs at all 101 budgets from exact permutation sums!
        ds_rand = rand_df[rand_df["dataset_id"] == ds_id]
        if len(ds_rand) != len(fold_ids) * 101:
            raise ValueError(f"Expected {len(fold_ids)*101} random detail rows for {ds_id}, got {len(ds_rand)}")
        rand_by_frac: dict[int, list[float]] = defaultdict(list)
        for _, rr in ds_rand.iterrows():
            denom = int(rr["n_permutations"]) * int(rr["eligible_defective_modules"])
            if denom <= 0:
                raise ValueError(f"Invalid random denominator in {ds_id} fold {rr['fold']}")
            recomp = int(rr["perm_found_sum"]) / denom
            if abs(recomp - float(rr["fold_mean_recall"])) > 1e-9:
                raise ValueError(f"Random curve sum mismatch in {ds_id} fold {rr['fold']}")
            rand_by_frac[round(float(rr["loc_fraction"]) * 100)].append(recomp)
        sub_rc = curve_df[(curve_df["dataset_id"] == ds_id) & (curve_df["policy"] == "random_baseline")].sort_values("loc_fraction")
        if len(sub_rc) != 101:
            raise ValueError(f"Expected 101 random curve rows for {ds_id}, got {len(sub_rc)}")
        for g in range(101):
            vals = np.asarray(rand_by_frac[g], dtype=np.float64)
            exp_mean = float(np.mean(vals))
            exp_std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            act_mean = _req_float(sub_rc.iloc[g]["mean_recall"], "mean_recall")
            act_std = _req_float(sub_rc.iloc[g]["std_recall"], "std_recall")
            if abs(exp_mean - act_mean) > 1e-5 or abs(exp_std - act_std) > 1e-5:
                raise ValueError(
                    f"Pre-pub random curve check failed for {ds_id}@{g}%: "
                    f"mean {exp_mean} vs {act_mean}, std {exp_std} vs {act_std}"
                )

    effort_curve_records = [
        (
            collection_id,
            phase07_run_id,
            str(r["dataset_id"]),
            str(r["policy"]),
            _req_float(r["loc_fraction"], "loc_fraction"),
            _safe_float(r["mean_recall"]),
            _safe_float(r["std_recall"]),
            _safe_str(r["null_reason"]),
        )
        for _, r in curve_df.iterrows()
    ]

    # Parse remaining tables from verified bytes
    rb_df = pd.read_csv(io.BytesIO(v06["bin_definitions.csv"][2]), float_precision="round_trip")
    ip_df = pd.read_csv(io.BytesIO(v06["itemset_parity.csv"][2]), float_precision="round_trip")
    rt_df = pd.read_csv(io.BytesIO(v06["runtime_summary.csv"][2]), float_precision="round_trip")
    re_df = pd.read_csv(io.BytesIO(v06["rules_fold_evaluation.csv"][2]), float_precision="round_trip")
    rs_df = pd.read_csv(io.BytesIO(v06["rule_stability.csv"][2]), float_precision="round_trip")
    sl_json = json.loads(v06["shortlist.json"][2].decode("utf-8"))

    ef_df = pd.read_csv(io.BytesIO(v07["effort_fold_results.csv"][2]), float_precision="round_trip")
    sf_df = pd.read_csv(io.BytesIO(v07["shap_fold_importance.csv"][2]), float_precision="round_trip")
    sg_df = pd.read_csv(io.BytesIO(v07["shap_global_importance.csv"][2]), float_precision="round_trip")
    sh_ex_json = json.loads(v07["shap_local_examples.json"][2].decode("utf-8"))

    cluster_mem_records: list[tuple[Any, ...]] = []
    cluster_pca_records: list[tuple[Any, ...]] = []
    kpf_records: list[tuple[Any, ...]] = []
    kbk_records: list[tuple[Any, ...]] = []
    dbg_records: list[tuple[Any, ...]] = []
    prof_records: list[tuple[Any, ...]] = []
    if m08 is not None and phase08_run_id is not None:
        kpf_df = pd.read_csv(io.BytesIO(v08["tables/kmeans_per_fit.csv"][2]), float_precision="round_trip")
        kbk_df = pd.read_csv(io.BytesIO(v08["tables/kmeans_by_k.csv"][2]), float_precision="round_trip")
        dbg_df = pd.read_csv(io.BytesIO(v08["tables/dbscan_grid.csv"][2]), float_precision="round_trip")
        for _, r in kpf_df.iterrows():
            kpf_records.append(
                (
                    collection_id, phase08_run_id, str(r["dataset_id"]), int(r["k"]), int(r["seed"]),
                    _req_float(r["inertia"], "inertia"), int(r["n_unique_clusters"]), _as_bool_int(r["collapsed"]),
                    int(r["smallest_cluster_count"]), _req_float(r["smallest_cluster_fraction"], "smallest_cluster_fraction"),
                    str(r["cluster_sizes_json"]), _safe_float(r["silhouette"]), _safe_str(r["silhouette_null_reason"]),
                    _req_float(r["mean_ari_with_other_seeds"], "mean_ari_with_other_seeds"),
                )
            )
        for _, r in kbk_df.iterrows():
            kbk_records.append(
                (
                    collection_id, phase08_run_id, str(r["dataset_id"]), int(r["k"]),
                    _as_bool_int(r["all_seeds_valid"]), int(r["valid_silhouette_count"]), int(r["collapsed_seed_count"]),
                    _safe_float(r["mean_silhouette"]), _req_float(r["std_silhouette"], "std_silhouette"),
                    _req_float(r["mean_pairwise_ari"], "mean_pairwise_ari"), _req_float(r["min_pairwise_ari"], "min_pairwise_ari"),
                    _req_float(r["max_pairwise_ari"], "max_pairwise_ari"), _req_float(r["mean_inertia"], "mean_inertia"),
                    _req_float(r["min_smallest_cluster_fraction"], "min_smallest_cluster_fraction"),
                )
            )
        for _, r in dbg_df.iterrows():
            dbg_records.append(
                (
                    collection_id, phase08_run_id, str(r["dataset_id"]), int(r["min_samples"]), int(r["eps_percentile"]),
                    _req_float(r["eps"], "eps"), int(r["n_clusters_excl_noise"]), int(r["noise_count"]),
                    _req_float(r["noise_fraction"], "noise_fraction"), int(r["non_noise_count"]),
                    _req_float(r["non_noise_coverage"], "non_noise_coverage"), int(r["largest_cluster_count"]),
                    int(r["smallest_cluster_count"]), str(r["cluster_sizes_json"]),
                    _safe_float(r["non_noise_silhouette"]), _safe_str(r["silhouette_null_reason"]),
                    _as_bool_int(r["meets_coverage_threshold"]),
                )
            )
        for ds_id in datasets:
            mem_df = pd.read_csv(io.BytesIO(v08[f"tables/{ds_id}_memberships.csv"][2]), float_precision="round_trip")
            if len(mem_df) != len(dev_ids_by_ds[ds_id]):
                raise ValueError(f"{ds_id}: cluster membership count mismatch")
            for _, r in mem_df.iterrows():
                rid = str(r["row_id"])
                if rid in holdout_ids_by_ds[ds_id] or rid not in dev_ids_by_ds[ds_id]:
                    raise ValueError(f"Cluster membership row_id '{rid}' violates development-only contract")
                cluster_mem_records.append(
                    (
                        collection_id, phase08_run_id, str(r["dataset_id"]), rid,
                        int(r["kmeans_k"]) if pd.notna(r["kmeans_k"]) else None,
                        int(r["kmeans_seed"]) if pd.notna(r["kmeans_seed"]) else None,
                        int(r["kmeans_cluster"]), _as_bool_int(r["dbscan_is_qualified_main"]), int(r["dbscan_cluster"]),
                    )
                )
            pca_df = pd.read_csv(io.BytesIO(v08[f"tables/{ds_id}_pca_coords.csv"][2]), float_precision="round_trip")
            for _, r in pca_df.iterrows():
                rid = str(r["row_id"])
                if rid in holdout_ids_by_ds[ds_id] or rid not in dev_ids_by_ds[ds_id]:
                    raise ValueError(f"Cluster PCA row_id '{rid}' violates development-only contract")
                cluster_pca_records.append(
                    (
                        collection_id, phase08_run_id, str(r["dataset_id"]), rid,
                        _req_float(r["pc1"], "pc1"), _req_float(r["pc2"], "pc2"),
                        int(r["kmeans_cluster"]), int(r["dbscan_cluster"]),
                    )
                )
        for algo, rel in (
            ("kmeans", "tables/kmeans_cluster_profiles.csv"),
            ("dbscan", "tables/dbscan_cluster_profiles.csv"),
        ):
            pdf = pd.read_csv(io.BytesIO(v08[rel][2]), float_precision="round_trip")
            med_cols = [c for c in pdf.columns if c.startswith("median_")]
            for _, r in pdf.iterrows():
                med_map = {c.removeprefix("median_"): float(r[c]) for c in med_cols}
                prof_records.append(
                    (
                        collection_id, phase08_run_id, str(r["dataset_id"]), algo, str(r["method"]),
                        int(r["cluster_id"]), _as_bool_int(r["is_noise"]), int(r["row_count"]),
                        _req_float(r["fraction_of_dev"], "fraction_of_dev"), int(r["distinct_predictor_groups"]),
                        str(r["largest_group_id"]), int(r["largest_group_rows"]),
                        _req_float(r["largest_group_share"], "largest_group_share"), int(r["defective_count"]),
                        int(r["non_defective_count"]), _req_float(r["defect_prevalence"], "defect_prevalence"),
                        _req_float(r["project_baseline_prevalence"], "project_baseline_prevalence"),
                        _req_float(r["prevalence_ratio_vs_baseline"], "prevalence_ratio_vs_baseline"),
                        json.dumps(med_map, sort_keys=True),
                    )
                )

    sl_rows_count = sum(len(items) for items in sl_json.values())
    curve_pt_count = sum(
        len(cdata.get("pr", [])) + len(cdata.get("roc", []))
        for cdata in curves_json.values()
    )
    sh_ex_count = sum(
        1
        for role_map in sh_ex_json.values()
        for rec in role_map.values()
        if rec is not None
    )
    expected_counts = {
        "dim_component_runs": 4 if m08 is not None else 3,
        "dim_artifact_digests": len(v05) + len(v06) + len(v07) + len(v08),
        "dim_datasets": len(ds_records),
        "dim_protocols": 2,
        "dim_dev_observations": len(dev_obs_records),
        "dim_models": len(MODEL_SPECS),
        "dim_policies": 5,
        "fact_oof_predictions": len(oof_records),
        "fact_model_fold_metrics": len(fold_metric_records),
        "fact_model_summaries": len(ms_df),
        "fact_protocol_comparison": len(pc_df),
        "fact_leakage_subgroups": len(ls_df),
        "fact_classification_curves": curve_pt_count,
        "fact_rule_bins": len(rb_df),
        "fact_itemset_parity": len(ip_df),
        "fact_rule_runtime": len(rt_df),
        "fact_rules_fold_evaluation": len(re_df),
        "fact_rule_stability": len(rs_df),
        "fact_rule_shortlist": sl_rows_count,
        "fact_effort_fold_results": len(ef_df),
        "fact_effort_summaries": len(es_df),
        "fact_effort_curves": len(effort_curve_records),
        "fact_random_fold_curve_details": len(rand_df),
        "fact_shap_fold_importance": len(sf_df),
        "fact_shap_global_importance": len(sg_df),
        "fact_shap_local_examples": sh_ex_count,
        "fact_kmeans_per_fit": len(kpf_records),
        "fact_kmeans_by_k": len(kbk_records),
        "fact_dbscan_grid": len(dbg_records),
        "fact_cluster_memberships": len(cluster_mem_records),
        "fact_cluster_pca_coords": len(cluster_pca_records),
        "fact_cluster_profiles": len(prof_records),
    }

    # 4. Verify target DB identity BEFORE opening write transaction
    db_existed = target_db.exists()
    if db_existed:
        _verify_existing_warehouse_identity(target_db)
    else:
        target_db.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(target_db), isolation_level=None)
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        if not db_existed:
            conn.executescript(WAREHOUSE_DDL)
            conn.execute(
                "INSERT OR IGNORE INTO schema_metadata (schema_version, created_at) VALUES (?, ?)",
                (WAREHOUSE_SCHEMA_VERSION, datetime.now(UTC).isoformat()),
            )

        existing = conn.execute(
            "SELECT manifest_sha256, expected_counts_json, logical_content_sha256 "
            "FROM dim_collections WHERE collection_id = ?",
            (collection_id,),
        ).fetchone()
        if existing is not None:
            if existing[0] == collection_manifest_sha:
                # Recompute actual SQL counts and content hash across ALL 32 tables before returning noop!
                act_counts, act_sha = _compute_collection_integrity_from_sql(conn, collection_id)
                if (
                    act_counts != expected_counts
                    or act_counts != json.loads(existing[1])
                    or act_sha != existing[2]
                ):
                    raise ValueError(
                        f"Existing collection '{collection_id}' is damaged/corrupted "
                        f"(counts or logical content digest mismatch). "
                        f"Use 'warehouse rebuild' into a new target rather than repeating ingest."
                    )
                return {
                    "status": "noop",
                    "collection_id": collection_id,
                    "manifest_sha256": collection_manifest_sha,
                    "logical_content_sha256": act_sha,
                    "db_path": str(target_db),
                }
            raise ValueError(
                f"Collection '{collection_id}' already exists with conflicting manifest SHA-256"
            )

        # Check repeated run_id with changed contents under a different collection_id
        comp_runs: list[tuple[Any, ...]] = [
            (
                collection_id, "phase05", phase05_run_id, "experiment_manifest.json",
                compute_sha256(m05_raw), "completed", str(m05["code_revision"]),
                None, None, None, None, str(m05["protocol_sha256"]), str(m05["created_at"]),
            ),
            (
                collection_id, "phase06", phase06_run_id, "rules_manifest.json",
                compute_sha256(m06_raw), "completed", str(m06["code_revision"]),
                None, None, None, None, str(m06["rules_config_sha256"]), str(m06["created_at"]),
            ),
            (
                collection_id, "phase07", phase07_run_id, "effort_manifest.json",
                compute_sha256(m07_raw), "completed", str(m07["code_revision"]),
                None, _safe_str(m07.get("supersedes_run_id")), _safe_str(m07.get("source_oof_run_id")),
                _safe_str(m07.get("reused_shap_from_run_id")), str(m07["effort_config_sha256"]), str(m07["created_at"]),
            ),
        ]
        if m08 is not None and m08_raw is not None:
            comp_runs.append(
                (
                    collection_id, "phase08", str(phase08_run_id), "run_manifest.json",
                    compute_sha256(m08_raw), "completed", str(m08["git_revision"]),
                    _safe_str(m08.get("clustering_source_sha256")), _safe_str(m08.get("supersedes_run_id")),
                    None, None, str(m08["config_sha256"]), str(m08["generated_at_utc"]),
                )
            )
        for cr in comp_runs:
            prev_r = conn.execute(
                "SELECT manifest_sha256 FROM dim_component_runs WHERE stage = ? AND run_id = ? LIMIT 1",
                (cr[1], cr[2]),
            ).fetchone()
            if prev_r is not None and prev_r[0] != cr[4]:
                raise ValueError(
                    f"Run ID '{cr[2]}' ({cr[1]}) already registered in another collection with different content"
                )

        conn.execute("BEGIN IMMEDIATE;")
        now_utc = datetime.now(UTC).isoformat()
        conn.execute(
            """INSERT INTO dim_collections
               (collection_id, collection_version, status, evidence_scope, holdout_excluded,
                has_clustering, manifest_sha256, expected_counts_json, logical_content_sha256,
                created_at, description)
               VALUES (?, ?, 'completed', 'development_only', 1, ?, ?, ?, ?, ?, ?)""",
            (
                collection_id,
                "1.0.0",
                1 if m08 is not None else 0,
                collection_manifest_sha,
                json.dumps(expected_counts, sort_keys=True),
                "",
                now_utc,
                description,
            ),
        )

        conn.executemany(
            """INSERT INTO dim_component_runs
               (collection_id, stage, run_id, manifest_filename, manifest_sha256, status,
                code_revision, source_digest, supersedes_run_id, source_oof_run_id,
                reused_shap_from_run_id, config_sha256, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            comp_runs,
        )

        art_rows: list[tuple[Any, ...]] = []
        for stage_lbl, run_id_v, vmap in (
            ("phase05", phase05_run_id, v05),
            ("phase06", phase06_run_id, v06),
            ("phase07", phase07_run_id, v07),
            *(
                [("phase08", str(phase08_run_id), v08)]
                if phase08_run_id is not None
                else []
            ),
        ):
            for rel, (_, sha, raw_b) in vmap.items():
                art_rows.append((collection_id, stage_lbl, run_id_v, rel, sha, len(raw_b)))
        conn.executemany("INSERT INTO dim_artifact_digests VALUES (?, ?, ?, ?, ?, ?)", art_rows)

        conn.executemany(
            "INSERT INTO dim_datasets VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ds_records,
        )
        conn.executemany(
            "INSERT INTO dim_protocols VALUES (?, ?, ?, ?, ?)",
            [
                (collection_id, "group_cv", str(m05["protocol_sha256"]), 1, "Primary 10-fold stratified group-aware development CV"),
                (collection_id, "conventional_cv", str(m05["protocol_sha256"]), 0, "Methodological comparator 10-fold conventional stratified CV (RQ5)"),
            ],
        )
        conn.executemany("INSERT INTO dim_dev_observations VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", dev_obs_records)
        conn.executemany(
            "INSERT INTO dim_models VALUES (?, ?, ?, ?, ?, ?)",
            [
                (
                    collection_id, ms.model_id, ms.display_name, ms.score_type,
                    1 if ms.requires_scaling else 0,
                    json.dumps(m05["model_configs"].get(ms.model_id, {}), sort_keys=True),
                )
                for ms in MODEL_SPECS
            ],
        )
        conn.executemany(
            "INSERT INTO dim_policies VALUES (?, ?, ?, ?, ?)",
            [
                (collection_id, "rf_score_per_loc", "RF Score / LOC", 0.20, "ascending_row_id"),
                (collection_id, "rf_raw_score", "RF Raw Score", 0.20, "ascending_row_id"),
                (collection_id, "smallest_first", "Smallest LOC First", 0.20, "ascending_row_id"),
                (collection_id, "largest_first", "Largest LOC First", 0.20, "ascending_row_id"),
                (collection_id, "random_baseline", "Random (1,000 perms)", 0.20, "seeded_rng"),
            ],
        )

        if _inject_mid_tx_error:
            raise RuntimeError("Injected mid-transaction failure")

        conn.executemany("INSERT INTO fact_oof_predictions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", oof_records)
        conn.executemany("INSERT INTO fact_model_fold_metrics VALUES (" + ",".join(["?"] * 32) + ")", fold_metric_records)
        conn.executemany(
            "INSERT INTO fact_model_summaries VALUES (" + ",".join(["?"] * 42) + ")",
            [
                (
                    collection_id, phase05_run_id, str(r["dataset_id"]), str(r["protocol_id"]), str(r["model_id"]),
                    str(r["display_name"]), str(r["score_type"]), _req_float(r["positive_prevalence"], "positive_prevalence"),
                    int(r["n_folds"]), int(r["total_val_samples"]), int(r["total_positives"]),
                    int(r["total_tp"]), int(r["total_fp"]), int(r["total_tn"]), int(r["total_fn"]),
                    _req_float(r["mean_fit_time_s"], "mean_fit_time_s"), _req_float(r["mean_pred_time_s"], "mean_pred_time_s"),
                    _req_float(r["total_fit_time_s"], "total_fit_time_s"), _req_float(r["total_pred_time_s"], "total_pred_time_s"),
                    _req_float(r["average_precision_mean"], "average_precision_mean"), _req_float(r["average_precision_std"], "average_precision_std"),
                    _safe_float(r["roc_auc_mean"]), _safe_float(r["roc_auc_std"]),
                    _req_float(r["accuracy_mean"], "accuracy_mean"), _req_float(r["accuracy_std"], "accuracy_std"),
                    _req_float(r["balanced_accuracy_mean"], "balanced_accuracy_mean"), _req_float(r["balanced_accuracy_std"], "balanced_accuracy_std"),
                    _req_float(r["precision_mean"], "precision_mean"), _req_float(r["precision_std"], "precision_std"),
                    _req_float(r["recall_mean"], "recall_mean"), _req_float(r["recall_std"], "recall_std"),
                    _req_float(r["f1_mean"], "f1_mean"), _req_float(r["f1_std"], "f1_std"),
                    _req_float(r["mcc_mean"], "mcc_mean"), _req_float(r["mcc_std"], "mcc_std"),
                    _req_float(r["pooled_average_precision"], "pooled_average_precision"), _safe_float(r["pooled_roc_auc"]),
                    _req_float(r["pooled_f1"], "pooled_f1"), _req_float(r["pooled_precision"], "pooled_precision"),
                    _req_float(r["pooled_recall"], "pooled_recall"), _req_float(r["pooled_mcc"], "pooled_mcc"),
                    int(r["rank_by_mean_ap"]),
                )
                for _, r in ms_df.iterrows()
            ],
        )
        conn.executemany(
            "INSERT INTO fact_protocol_comparison VALUES (" + ",".join(["?"] * 33) + ")",
            [
                (
                    collection_id, phase05_run_id, str(r["dataset_id"]), str(r["model_id"]), str(r["display_name"]),
                    _req_float(r["group_average_precision_mean"], "group_average_precision_mean"),
                    _req_float(r["conv_average_precision_mean"], "conv_average_precision_mean"),
                    _req_float(r["delta_average_precision"], "delta_average_precision"),
                    _req_float(r["delta_average_precision_pp"], "delta_average_precision_pp"),
                    _safe_float(r["group_roc_auc_mean"]), _safe_float(r["conv_roc_auc_mean"]),
                    _safe_float(r["delta_roc_auc"]), _safe_float(r["delta_roc_auc_pp"]),
                    _req_float(r["group_f1_mean"], "group_f1_mean"), _req_float(r["conv_f1_mean"], "conv_f1_mean"),
                    _req_float(r["delta_f1"], "delta_f1"), _req_float(r["delta_f1_pp"], "delta_f1_pp"),
                    _req_float(r["group_precision_mean"], "group_precision_mean"), _req_float(r["conv_precision_mean"], "conv_precision_mean"),
                    _req_float(r["delta_precision"], "delta_precision"), _req_float(r["delta_precision_pp"], "delta_precision_pp"),
                    _req_float(r["group_recall_mean"], "group_recall_mean"), _req_float(r["conv_recall_mean"], "conv_recall_mean"),
                    _req_float(r["delta_recall"], "delta_recall"), _req_float(r["delta_recall_pp"], "delta_recall_pp"),
                    _req_float(r["group_balanced_accuracy_mean"], "group_balanced_accuracy_mean"),
                    _req_float(r["conv_balanced_accuracy_mean"], "conv_balanced_accuracy_mean"),
                    _req_float(r["delta_balanced_accuracy"], "delta_balanced_accuracy"),
                    _req_float(r["delta_balanced_accuracy_pp"], "delta_balanced_accuracy_pp"),
                    _req_float(r["group_mcc_mean"], "group_mcc_mean"), _req_float(r["conv_mcc_mean"], "conv_mcc_mean"),
                    _req_float(r["delta_mcc"], "delta_mcc"), _req_float(r["delta_mcc_pp"], "delta_mcc_pp"),
                )
                for _, r in pc_df.iterrows()
            ],
        )
        conn.executemany(
            "INSERT INTO fact_leakage_subgroups VALUES (" + ",".join(["?"] * 22) + ")",
            [
                (
                    collection_id, phase05_run_id, str(r["dataset_id"]), str(r["model_id"]),
                    str(r["display_name"]), str(r["subgroup"]), int(r["n_samples"]),
                    int(r["positive_count"]), int(r["negative_count"]),
                    _req_float(r["positive_prevalence"], "positive_prevalence"),
                    int(r["tp"]), int(r["fp"]), int(r["tn"]), int(r["fn"]),
                    _req_float(r["average_precision"], "average_precision"), _safe_float(r["roc_auc"]),
                    _req_float(r["accuracy"], "accuracy"), _req_float(r["balanced_accuracy"], "balanced_accuracy"),
                    _req_float(r["precision"], "precision"), _req_float(r["recall"], "recall"),
                    _req_float(r["f1"], "f1"), _req_float(r["mcc"], "mcc"),
                )
                for _, r in ls_df.iterrows()
            ],
        )

        curve_pt_rows: list[tuple[Any, ...]] = []
        for ds_model_key, cdata in curves_json.items():
            ds_id_k, model_k = ds_model_key.split(":", 1)
            for idx, pt in enumerate(cdata.get("pr", [])):
                curve_pt_rows.append(
                    (collection_id, phase05_run_id, ds_id_k, "group_cv", model_k, "pr", idx, float(pt["recall"]), float(pt["precision"]))
                )
            for idx, pt in enumerate(cdata.get("roc", [])):
                curve_pt_rows.append(
                    (collection_id, phase05_run_id, ds_id_k, "group_cv", model_k, "roc", idx, float(pt["fpr"]), float(pt["tpr"]))
                )
        conn.executemany("INSERT INTO fact_classification_curves VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", curve_pt_rows)

        conn.executemany(
            "INSERT INTO fact_rule_bins VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    collection_id, phase06_run_id, str(r["dataset_id"]), int(r["fold"]),
                    str(r["feature_name"]), str(r["mode"]), str(r["cut_points"]), str(r["intervals"]),
                    _req_float(r["train_min"], "train_min"), _req_float(r["train_max"], "train_max"),
                )
                for _, r in rb_df.iterrows()
            ],
        )
        conn.executemany(
            "INSERT INTO fact_itemset_parity VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    collection_id, phase06_run_id, str(r["dataset_id"]), int(r["fold"]),
                    int(r["n_train"]), int(r["effective_min_count"]),
                    int(r["apriori_itemsets"]), int(r["fpgrowth_itemsets"]), int(r["exhaustive_itemsets"]),
                    _as_bool_int(r["exact_parity"]),
                )
                for _, r in ip_df.iterrows()
            ],
        )
        conn.executemany(
            "INSERT INTO fact_rule_runtime VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    collection_id, phase06_run_id, str(r["dataset_id"]), int(r["fold"]),
                    int(r["n_train"]), _req_float(r["encoding_time_s"], "encoding_time_s"),
                    _req_float(r["apriori_median_s"], "apriori_median_s"), _req_float(r["apriori_iqr_s"], "apriori_iqr_s"),
                    _req_float(r["fpgrowth_median_s"], "fpgrowth_median_s"), _req_float(r["fpgrowth_iqr_s"], "fpgrowth_iqr_s"),
                )
                for _, r in rt_df.iterrows()
            ],
        )
        conn.executemany(
            "INSERT INTO fact_rules_fold_evaluation VALUES (" + ",".join(["?"] * 31) + ")",
            [
                (
                    collection_id, phase06_run_id, str(r["dataset_id"]), int(r["fold"]),
                    str(r["pattern_id"]), str(r["exact_rule_id"]), int(r["antecedent_size"]), _as_bool_int(r["is_redundant"]),
                    int(r["train_n"]), int(r["train_positives"]), int(r["train_count_x"]), int(r["train_count_x_pos"]),
                    _req_float(r["train_coverage"], "train_coverage"), _req_float(r["train_support"], "train_support"),
                    _req_float(r["train_confidence"], "train_confidence"), _req_float(r["train_lift"], "train_lift"),
                    _req_float(r["train_conf_gain"], "train_conf_gain"), int(r["train_covered_groups"]),
                    _req_float(r["train_largest_group_frac"], "train_largest_group_frac"),
                    int(r["val_n"]), int(r["val_positives"]), int(r["val_count_x"]), int(r["val_count_x_pos"]),
                    _req_float(r["val_coverage"], "val_coverage"), _req_float(r["val_support"], "val_support"),
                    _safe_float(r["val_confidence"]), _safe_float(r["val_lift"]), _safe_float(r["val_conf_gain"]),
                    int(r["val_covered_groups"]), _safe_float(r["val_largest_group_frac"]), _safe_str(r["val_undefined_reason"]),
                )
                for _, r in re_df.iterrows()
            ],
        )
        conn.executemany(
            "INSERT INTO fact_rule_stability VALUES (" + ",".join(["?"] * 17) + ")",
            [
                (
                    collection_id, phase06_run_id, str(r["dataset_id"]), str(r["pattern_id"]),
                    int(r["antecedent_size"]), int(r["training_fold_count"]), int(r["evaluable_val_folds"]),
                    int(r["non_redundant_folds"]), int(r["distinct_exact_rules"]),
                    _req_float(r["median_train_lift"], "median_train_lift"), _safe_float(r["median_val_confidence"]),
                    _safe_float(r["median_val_lift"]), _safe_float(r["iqr_val_lift"]),
                    _req_float(r["median_val_coverage"], "median_val_coverage"), _safe_float(r["frac_evaluable_lift_gt1"]),
                    int(r["total_val_matches"]), int(r["total_val_pos_matches"]),
                )
                for _, r in rs_df.iterrows()
            ],
        )
        sl_rows: list[tuple[Any, ...]] = []
        for ds_id_k, items in sl_json.items():
            for rank_idx, rec in enumerate(items, start=1):
                sl_rows.append((collection_id, phase06_run_id, ds_id_k, rank_idx, str(rec["pattern_id"]), json.dumps(rec, sort_keys=True)))
        conn.executemany("INSERT INTO fact_rule_shortlist VALUES (?, ?, ?, ?, ?, ?)", sl_rows)

        conn.executemany(
            "INSERT INTO fact_effort_fold_results VALUES (" + ",".join(["?"] * 14) + ")",
            [
                (
                    collection_id, phase07_run_id, str(r["dataset_id"]), int(r["fold"]), str(r["policy"]),
                    int(r["eligible_modules"]), _req_float(r["eligible_loc"], "eligible_loc"),
                    _req_float(r["budget_loc"], "budget_loc"), int(r["eligible_defective_modules"]),
                    _req_float(r["modules_reviewed"], "modules_reviewed"), _req_float(r["spent_loc"], "spent_loc"),
                    _req_float(r["spent_loc_pct"], "spent_loc_pct"), _req_float(r["found_defective_modules"], "found_defective_modules"),
                    _safe_float(r["recall_at_20pct_loc"]),
                )
                for _, r in ef_df.iterrows()
            ],
        )
        conn.executemany(
            "INSERT INTO fact_effort_summaries VALUES (" + ",".join(["?"] * 13) + ")",
            [
                (
                    collection_id, phase07_run_id, str(r["dataset_id"]), str(r["policy"]),
                    _safe_float(r["fold_recall_mean"]), _req_float(r["fold_recall_std"], "fold_recall_std"),
                    _safe_float(r["pooled_recall_at_20pct_loc"]), _req_float(r["pooled_modules_reviewed"], "pooled_modules_reviewed"),
                    int(r["pooled_eligible_modules"]), _req_float(r["pooled_spent_loc"], "pooled_spent_loc"),
                    _req_float(r["pooled_eligible_loc"], "pooled_eligible_loc"), _req_float(r["pooled_found_defective"], "pooled_found_defective"),
                    int(r["pooled_eligible_defective"]),
                )
                for _, r in es_df.iterrows()
            ],
        )
        conn.executemany("INSERT INTO fact_effort_curves VALUES (?, ?, ?, ?, ?, ?, ?, ?)", effort_curve_records)
        conn.executemany(
            "INSERT INTO fact_random_fold_curve_details VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    collection_id, phase07_run_id, str(r["dataset_id"]), int(r["fold"]),
                    _req_float(r["loc_fraction"], "loc_fraction"), int(r["n_permutations"]),
                    int(r["eligible_defective_modules"]), int(r["perm_found_sum"]),
                    _safe_float(r["fold_mean_recall"]), _safe_float(r["empirical_min_recall"]), _safe_float(r["empirical_max_recall"]),
                )
                for _, r in rand_df.iterrows()
            ],
        )
        conn.executemany(
            "INSERT INTO fact_shap_fold_importance VALUES (?, ?, ?, ?, ?, ?)",
            [
                (collection_id, phase07_run_id, str(r["dataset_id"]), int(r["fold"]), str(r["feature_name"]), _req_float(r["mean_abs_shap"], "mean_abs_shap"))
                for _, r in sf_df.iterrows()
            ],
        )
        conn.executemany(
            "INSERT INTO fact_shap_global_importance VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    collection_id, phase07_run_id, str(r["dataset_id"]), str(r["feature_name"]),
                    int(r["folds_present"]), _req_float(r["mean_abs_shap"], "mean_abs_shap"),
                    _req_float(r["std_abs_shap"], "std_abs_shap"), int(r["rank"]),
                )
                for _, r in sg_df.iterrows()
            ],
        )
        sh_ex_rows: list[tuple[Any, ...]] = []
        for ds_id_k, role_map in sh_ex_json.items():
            for role_k, rec in role_map.items():
                if rec is None:
                    continue
                rid = str(rec["row_id"])
                if rid in holdout_ids_by_ds[ds_id_k] or rid not in dev_ids_by_ds[ds_id_k]:
                    raise ValueError(f"SHAP example row_id '{rid}' violates development-only contract")
                sh_ex_rows.append(
                    (
                        collection_id, phase07_run_id, ds_id_k, role_k, rid, str(rec["group_id"]),
                        int(rec["fold"]), int(rec["true_target"]), int(rec["pred_target"]),
                        _req_float(rec["rf_score"], "rf_score"), _req_float(rec["loc"], "loc"),
                        _req_float(rec["base_value"], "base_value"), _req_float(rec["shap_sum"], "shap_sum"),
                        str(rec["top_feature"]), _req_float(rec["top_feature_shap"], "top_feature_shap"),
                        json.dumps(rec["shap_vector"], sort_keys=True),
                    )
                )
        conn.executemany("INSERT INTO fact_shap_local_examples VALUES (" + ",".join(["?"] * 16) + ")", sh_ex_rows)

        if m08 is not None and phase08_run_id is not None:
            conn.executemany("INSERT INTO fact_kmeans_per_fit VALUES (" + ",".join(["?"] * 14) + ")", kpf_records)
            conn.executemany("INSERT INTO fact_kmeans_by_k VALUES (" + ",".join(["?"] * 14) + ")", kbk_records)
            conn.executemany("INSERT INTO fact_dbscan_grid VALUES (" + ",".join(["?"] * 17) + ")", dbg_records)
            conn.executemany("INSERT INTO fact_cluster_memberships VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", cluster_mem_records)
            conn.executemany("INSERT INTO fact_cluster_pca_coords VALUES (?, ?, ?, ?, ?, ?, ?, ?)", cluster_pca_records)
            conn.executemany("INSERT INTO fact_cluster_profiles VALUES (" + ",".join(["?"] * 19) + ")", prof_records)

        # Verify stored rows across all 32 tables and record logical_content_sha256 before committing!
        act_counts, logical_content_sha = _compute_collection_integrity_from_sql(conn, collection_id)
        if act_counts != expected_counts:
            raise AssertionError(
                f"Post-insert SQL row count verification failed: {act_counts} != {expected_counts}"
            )
        conn.execute(
            "UPDATE dim_collections SET logical_content_sha256 = ? WHERE collection_id = ?",
            (logical_content_sha, collection_id),
        )

        conn.execute("COMMIT;")
        return {
            "status": "ingested",
            "collection_id": collection_id,
            "manifest_sha256": collection_manifest_sha,
            "logical_content_sha256": logical_content_sha,
            "db_path": str(target_db),
            "datasets": datasets,
            "has_clustering": m08 is not None,
        }
    except Exception:
        if conn.in_transaction:
            conn.execute("ROLLBACK;")
        raise
    finally:
        conn.close()


def verify_warehouse_collection(
    collection_id: str,
    db_path: Path | None = None,
    paths: ResearchPaths | None = None,
) -> dict[str, Any]:
    """Verify schema version, foreign keys, zero holdout leakage, counts, and logical content digest."""
    target_db = db_path or default_warehouse_db_path(paths)
    if not target_db.exists():
        raise FileNotFoundError(f"Warehouse database not found: {target_db}")

    _verify_existing_warehouse_identity(target_db)
    uri = f"file:{target_db.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        fk_violations = conn.execute("PRAGMA foreign_key_check").fetchall()
        if fk_violations:
            raise AssertionError(f"Foreign key violations detected: {fk_violations}")

        col = conn.execute(
            "SELECT status, evidence_scope, holdout_excluded, has_clustering, manifest_sha256, "
            "expected_counts_json, logical_content_sha256 "
            "FROM dim_collections WHERE collection_id = ?",
            (collection_id,),
        ).fetchone()
        if col is None:
            raise ValueError(f"Collection not found: {collection_id}")
        if col[0] != "completed" or col[1] != "development_only" or col[2] != 1:
            raise AssertionError(f"Invalid collection governance state for '{collection_id}'")

        holdout_leak = conn.execute(
            "SELECT COUNT(*) FROM dim_dev_observations WHERE collection_id = ? AND partition_name != 'development'",
            (collection_id,),
        ).fetchone()[0]
        if holdout_leak != 0:
            raise AssertionError(f"Non-development observations found: {holdout_leak}")

        expected_counts = json.loads(col[5])
        expected_logical_sha = str(col[6])
        actual_counts, actual_logical_sha = _compute_collection_integrity_from_sql(conn, collection_id)
        if actual_counts != expected_counts:
            raise AssertionError(f"Stored row count mismatch: {actual_counts} != {expected_counts}")
        if actual_logical_sha != expected_logical_sha:
            raise AssertionError(
                f"Stored logical content digest mismatch: {actual_logical_sha} != {expected_logical_sha}"
            )

        return {
            "verified": True,
            "schema_version": WAREHOUSE_SCHEMA_VERSION,
            "collection_id": collection_id,
            "manifest_sha256": col[4],
            "logical_content_sha256": actual_logical_sha,
            "has_clustering": bool(col[3]),
            "counts": actual_counts,
        }
    finally:
        conn.close()


def rebuild_warehouse_collection(
    collection_id: str,
    phase05_run_id: str,
    phase06_run_id: str,
    phase07_run_id: str,
    phase08_run_id: str | None = None,
    paths: ResearchPaths | None = None,
    db_path: Path | None = None,
    replace: bool = False,
    verify_upstream_md5: bool = True,
) -> dict[str, Any]:
    """Failure-safe rebuild in a unique temp DB on the destination filesystem."""
    resolved = paths or ResearchPaths.default()
    target_db = db_path or default_safe_rebuild_db_path(resolved)

    if target_db.exists():
        if not replace:
            raise FileExistsError(
                f"Target '{target_db}' already exists. Pass replace=True (or --replace) to overwrite after verification."
            )
        _verify_existing_warehouse_identity(target_db)
        for j_sfx in ("-wal", "-journal"):
            jp = Path(str(target_db) + j_sfx)
            if jp.exists() and jp.stat().st_size > 0:
                raise ValueError(
                    f"Refusing to replace '{target_db}' with active journal/WAL '{jp.name}'; rebuild into a fresh path."
                )
        ro_conn = sqlite3.connect(f"file:{target_db.resolve().as_posix()}?mode=ro", uri=True)
        try:
            other_cols = [
                r[0]
                for r in ro_conn.execute(
                    "SELECT collection_id FROM dim_collections WHERE collection_id != ?",
                    (collection_id,),
                ).fetchall()
            ]
        finally:
            ro_conn.close()
        if other_cols:
            raise ValueError(
                f"Refusing to replace '{target_db}' because it contains other collections {sorted(other_cols)}; "
                f"rebuild into a fresh output path instead."
            )

    target_db.parent.mkdir(parents=True, exist_ok=True)
    tmp_db = target_db.with_name(f".{target_db.name}.{uuid.uuid4().hex}.tmp")
    try:
        res = ingest_collection(
            collection_id=collection_id,
            phase05_run_id=phase05_run_id,
            phase06_run_id=phase06_run_id,
            phase07_run_id=phase07_run_id,
            phase08_run_id=phase08_run_id,
            paths=resolved,
            db_path=tmp_db,
            verify_upstream_md5=verify_upstream_md5,
        )
        ver = verify_warehouse_collection(collection_id, db_path=tmp_db, paths=resolved)
        os.replace(tmp_db, target_db)
        return {**res, "db_path": str(target_db), "verification": ver}
    except Exception:
        _cleanup_sqlite_temp_files(tmp_db)
        raise
