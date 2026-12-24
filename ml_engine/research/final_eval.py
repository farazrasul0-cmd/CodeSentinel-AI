"""Phase 11 freeze, locked final-holdout evaluation, verification, and clean reproduction."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn

from ml_engine.research.data.acquisition import verify_dataset
from ml_engine.research.data.loaders import parse_arff
from ml_engine.research.data.provenance import ResearchPaths, load_manifest


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
from ml_engine.research.data.registry import get_dataset_spec
from ml_engine.research.data.validation import normalize_target_label
from ml_engine.research.effort import (
    default_effort_config_path,
    evaluate_prefix_budget,
    evaluate_prefix_curve_on_grid,
    evaluate_random_permutations_on_grid,
    load_effort_config,
    rank_policy_rows,
)
from ml_engine.research.metrics import (
    compute_classification_metrics,
    compute_curve_points,
)
from ml_engine.research.models import (
    MODEL_SPECS,
    extract_positive_score,
    get_model_config_snapshot,
)
from ml_engine.research.preprocessing import (
    build_fold_preprocessor,
)
from ml_engine.research.rules import (
    _eval_rule_on_cohort,
    _exact_rule_id,
    _pattern_id,
    default_rules_config_path,
    exhaustive_count_frequent_itemsets,
    fit_fold_tertiles,
    load_rules_config,
    mine_apriori,
    mine_fpgrowth,
)

CONFIRM_UNLOCK_TOKEN = "YES_EVALUATE_FINAL_HOLDOUT"
FREEZE_SCHEMA_VERSION = "phase11-freeze-v1.0"
FINAL_RUN_SCHEMA_VERSION = "phase11-final-v1.0"
STUDY_RECORD_FILENAME = "phase11_study_record.json"
LOCK_FILENAME = ".phase11_eval.lock"


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _git_info(repo_root: Path) -> dict[str, Any]:
    def _run(args: list[str]) -> str:
        try:
            res = subprocess.run(
                ["git", *args],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                check=False,
            )
            return res.stdout.strip()
        except OSError:
            return ""

    head = _run(["rev-parse", "HEAD"])
    branch = _run(["rev-parse", "--abbrev-ref", "HEAD"])
    status = _run(["status", "--porcelain", "--untracked-files=no"])
    relevant_dirty = [
        line
        for line in status.splitlines()
        if line.strip()
        and any(
            p in line
            for p in ("ml_engine/research/", "research/configs/", "research/manifests/", "research/splits/")
        )
    ]
    return {
        "head": head,
        "branch": branch,
        "relevant_dirty": relevant_dirty,
    }


def _raw_arff_path(paths: ResearchPaths, ds_id: str) -> Path:
    manifest = load_manifest(paths.manifest_path(ds_id))
    return paths.raw_file_path(ds_id, manifest.original_filename)


def _partition_manifest_path(paths: ResearchPaths, ds_id: str) -> Path:
    return paths.manifests_dir / f"{ds_id.lower()}.partition.manifest.json"


def _primary_split_path(paths: ResearchPaths, ds_id: str) -> Path:
    return paths.interim_dataset_dir(ds_id) / "partitions" / "primary_split.csv"


def _group_cv_path(paths: ResearchPaths, ds_id: str) -> Path:
    return paths.interim_dataset_dir(ds_id) / "partitions" / "dev_group_cv_folds.csv"


def _read_primary_assignments(primary_csv: Path) -> dict[str, dict[str, Any]]:
    """Read row_id -> {group_id, partition, source_row_index} from frozen primary split CSV."""
    assignments: dict[str, dict[str, Any]] = {}
    with primary_csv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rid = str(row["row_id"])
            if rid in assignments:
                raise ValueError(f"Duplicate row_id {rid} in {primary_csv}")
            src_raw = row.get("source_row_index")
            assignments[rid] = {
                "group_id": str(row["group_id"]),
                "partition": str(row["partition"]),
                "source_row_index": int(src_raw) if src_raw not in (None, "") else None,
            }
    return assignments


def _index_assignments_by_source(assignments: dict[str, dict[str, Any]]) -> dict[int, tuple[str, dict[str, Any]]]:
    by_src: dict[int, tuple[str, dict[str, Any]]] = {}
    for rid, info in assignments.items():
        s_idx = info.get("source_row_index")
        if s_idx is not None:
            by_src[int(s_idx)] = (rid, info)
    return by_src


def _verify_split_disjointness(
    assignments: dict[str, dict[str, Any]],
    dataset_id: str,
) -> tuple[set[str], set[str], set[str], set[str]]:
    dev_rows: set[str] = set()
    holdout_rows: set[str] = set()
    dev_groups: set[str] = set()
    holdout_groups: set[str] = set()
    for rid, info in assignments.items():
        part = info["partition"]
        gid = info["group_id"]
        if part == "development":
            dev_rows.add(rid)
            dev_groups.add(gid)
        elif part == "final_holdout_LOCKED":
            holdout_rows.add(rid)
            holdout_groups.add(gid)
        else:
            raise ValueError(f"{dataset_id}: unexpected partition {part!r} for row {rid}")
    if dev_rows & holdout_rows:
        raise ValueError(f"{dataset_id}: overlapping row_ids between dev and holdout")
    if dev_groups & holdout_groups:
        raise ValueError(f"{dataset_id}: overlapping group_ids between dev and holdout")
    return dev_rows, holdout_rows, dev_groups, holdout_groups


def _select_model_from_dev_v2(paths: ResearchPaths, dataset_id: str) -> str:
    sel_csv = paths.runs_dir / "phase05-dev-v2" / "model_summary.csv"
    if not sel_csv.exists():
        raise FileNotFoundError(f"Missing phase05-dev-v2 model summary: {sel_csv}")
    order_map = {spec.model_id: idx for idx, spec in enumerate(MODEL_SPECS)}
    candidates: list[dict[str, Any]] = []
    with sel_csv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["dataset_id"] == dataset_id and row["protocol_id"] == "group_cv":
                candidates.append(row)
    if len(candidates) != len(MODEL_SPECS):
        raise ValueError(f"{dataset_id}: expected {len(MODEL_SPECS)} group_cv candidates, got {len(candidates)}")
    candidates.sort(
        key=lambda r: (
            -float(r["average_precision_mean"]),
            -float(r["f1_mean"]),
            -float(r["recall_mean"]),
            order_map[str(r["model_id"])],
        )
    )
    selected = str(candidates[0]["model_id"])
    if selected != "M5_RandomForest":
        raise ValueError(f"{dataset_id}: expected M5_RandomForest from phase05-dev-v2, got {selected}")
    return selected


def _frozen_shortlist_from_phase06(paths: ResearchPaths, dataset_id: str) -> list[dict[str, Any]]:
    shortlist_json = paths.runs_dir / "phase06-dev" / "shortlist.json"
    if shortlist_json.exists():
        data = json.loads(shortlist_json.read_text(encoding="utf-8"))
        entries = data.get(dataset_id, [])
        rows = [
            {
                "shortlist_rank": idx,
                "pattern_id": str(r["pattern_id"]),
                "antecedent_size": int(r["antecedent_size"]),
                "dev_training_fold_count": int(r["training_fold_count"]),
                "dev_evaluable_val_folds": int(r["evaluable_val_folds"]),
                "dev_non_redundant_folds": int(r["non_redundant_folds"]),
            }
            for idx, r in enumerate(entries, start=1)
        ]
        if len(rows) != 5:
            raise ValueError(f"{dataset_id}: expected 5 frozen Phase 06 shortlist patterns, got {len(rows)}")
        return rows

    shortlist_csv = paths.runs_dir / "phase06-dev" / "tables" / "rule_shortlist.csv"
    if not shortlist_csv.exists():
        raise FileNotFoundError(f"Missing phase06-dev shortlist: {shortlist_json}")
    csv_rows: list[dict[str, Any]] = []
    with shortlist_csv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["dataset_id"] == dataset_id:
                csv_rows.append(
                    {
                        "shortlist_rank": int(row["shortlist_rank"]),
                        "pattern_id": str(row["pattern_id"]),
                        "antecedent_size": int(row["antecedent_size"]),
                        "dev_training_fold_count": int(row["training_fold_count"]),
                        "dev_evaluable_val_folds": int(row["evaluable_val_folds"]),
                        "dev_non_redundant_folds": int(row["non_redundant_folds"]),
                    }
                )
    csv_rows.sort(key=lambda r: int(r["shortlist_rank"]))
    if len(csv_rows) != 5:
        raise ValueError(f"{dataset_id}: expected 5 frozen Phase 06 shortlist patterns, got {len(csv_rows)}")
    return csv_rows


def prepare_freeze(
    paths: ResearchPaths | None = None,
    out_config: Path | None = None,
    out_rationale: Path | None = None,
    verify_upstream_md5: bool = True,
) -> dict[str, Any]:
    """Build immutable Phase 11 freeze config & rationale without opening final holdout data."""
    resolved = paths or ResearchPaths.default()
    repo_root = resolved.root.parent
    cfg_path = out_config or (resolved.configs_dir / "frozen_v1.json")
    rat_path = out_rationale or (repo_root / "docs" / "academic" / "FINAL_FREEZE.md")

    protocol_path = resolved.configs_dir / "protocol_v1.json"
    rules_cfg_path = default_rules_config_path(resolved)
    effort_cfg_path = default_effort_config_path(resolved)
    protocol_cfg = json.loads(protocol_path.read_text(encoding="utf-8"))
    rules_cfg = load_rules_config(rules_cfg_path)
    effort_cfg = load_effort_config(effort_cfg_path)

    datasets_block: dict[str, Any] = {}
    for ds_id in ("kc1", "jm1"):
        verify_dataset(ds_id, paths=resolved, verify_upstream_md5=verify_upstream_md5)
        manifest = load_manifest(resolved.manifest_path(ds_id))
        pm_path = _partition_manifest_path(resolved, ds_id)
        pm = json.loads(pm_path.read_text(encoding="utf-8"))
        primary_csv = _primary_split_path(resolved, ds_id)
        group_cv_csv = _group_cv_path(resolved, ds_id)
        assignments = _read_primary_assignments(primary_csv)
        dev_rows, holdout_rows, dev_groups, holdout_groups = _verify_split_disjointness(assignments, ds_id)

        selected_model = _select_model_from_dev_v2(resolved, ds_id)
        frozen_rules = _frozen_shortlist_from_phase06(resolved, ds_id)
        spec = get_dataset_spec(ds_id)
        raw_arff = _raw_arff_path(resolved, ds_id)
        datasets_block[ds_id] = {
            "dataset_id": ds_id,
            "openml_id": spec.openml_id,
            "dataset_version": manifest.dataset_version,
            "raw_relpath": str(raw_arff.relative_to(resolved.root).as_posix()),
            "raw_sha256": manifest.local_sha256,
            "partition_manifest_sha256": sha256_file(pm_path),
            "primary_split_sha256": sha256_file(primary_csv),
            "group_cv_sha256": sha256_file(group_cv_csv),
            "dev_row_count": len(dev_rows),
            "holdout_row_count": len(holdout_rows),
            "dev_group_count": len(dev_groups),
            "holdout_group_count": len(holdout_groups),
            "expected_dev_count": int(pm["primary_split"]["development"]["observations"]),
            "expected_holdout_count": int(pm["primary_split"]["final_holdout_LOCKED"]["observations"]),
            "selected_model_id": selected_model,
            "frozen_shortlist_patterns": frozen_rules,
        }
        if len(dev_rows) != datasets_block[ds_id]["expected_dev_count"]:
            raise ValueError(f"{ds_id}: dev_row_count mismatch")
        if len(holdout_rows) != datasets_block[ds_id]["expected_holdout_count"]:
            raise ValueError(f"{ds_id}: holdout_row_count mismatch")

    payload: dict[str, Any] = {
        "schema_version": FREEZE_SCHEMA_VERSION,
        "created_at_utc": _utc_now(),
        "seed": 42,
        "dependencies": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "source_configs": {
            "protocol_v1_sha256": sha256_file(protocol_path),
            "rules_v1_sha256": sha256_file(rules_cfg_path),
            "effort_v1_sha256": sha256_file(effort_cfg_path),
        },
        "feature_allowlist": list(protocol_cfg["feature_allowlist"]),
        "exclusions": ["row_id", "group_id", "dataset_id", "partition", "defects"],
        "rq1": {
            "selection_source_run": "phase05-dev-v2",
            "selection_protocol": "group_cv",
            "models": [get_model_config_snapshot(spec) for spec in MODEL_SPECS],
            "prediction_semantics": {
                "positive_class": 1,
                "decision_function_models": ["M4_RBF_SVC"],
                "probability_models": [s.model_id for s in MODEL_SPECS if s.model_id != "M4_RBF_SVC"],
            },
        },
        "rq2": {
            "source_run": "phase06-dev",
            "features": list(rules_cfg["features"]),
            "min_support": float(rules_cfg.get("mining", rules_cfg)["min_support"]),
            "min_joint_count": int(rules_cfg.get("mining", rules_cfg)["min_joint_count"]),
            "min_confidence": float(rules_cfg.get("mining", rules_cfg)["min_confidence"]),
            "min_lift_exclusive": float(
                rules_cfg.get("mining", rules_cfg).get(
                    "min_lift_exclusive", rules_cfg.get("mining", rules_cfg).get("min_lift", 1.0)
                )
            ),
            "absent_or_failing_policy": "retain_with_status_and_reason_no_backfill",
        },
        "rq3": {
            "source_run": "phase07-dev-v2",
            "budget_fraction": float(effort_cfg["budget_fraction"]),
            "deterministic_policies": [
                p for p in effort_cfg.get("deterministic_policies", effort_cfg.get("policies", [])) if p != "random_baseline"
            ],
            "random_permutations": int(effort_cfg["random_permutations"]),
            "random_seed": int(effort_cfg["random_seed"]),
            "tie_breaker": "ascending_row_id",
            "stop_rule": "whole_module_stop_before_overflow",
            "grid_points": 101,
        },
        "uncertainty": {
            "method": "paired_group_bootstrap",
            "n_draws": 1000,
            "seed": 42,
            "ci_level": 0.95,
            "contrasts": [
                "selected_minus_dummy_ap",
                "rf_score_per_loc_minus_smallest_first_recall_at_20pct",
            ],
        },
        "tolerances": {"metric_abs_tol": 1e-12, "ap_abs_tol": 1e-12},
        "datasets": datasets_block,
    }

    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    freeze_sha = sha256_file(cfg_path)

    rat_lines = [
        "# Phase 11 Frozen Evaluation Protocol & Rationale",
        "",
        f"- **Schema Version:** `{FREEZE_SCHEMA_VERSION}`",
        f"- **Config File:** `{cfg_path.as_posix()}`",
        f"- **Freeze SHA-256:** `{freeze_sha}`",
        "- **Seed:** `42`",
        "",
        "## Predeclared Choices (Development-Only)",
        "- **RQ1 (Supervised Classification):** Seven frozen pipelines (`M0`–`M6`) refitted on each project's full development cohort (`1,687` KC1, `8,707` JM1). Selected candidate from `phase05-dev-v2` (`group_cv` mean AP): `M5_RandomForest` for both KC1 and JM1.",
        "- **RQ2 (Association Rules):** Fixed 6-feature tertile binning (`loc`, `v(g)`, `ev(g)`, `v`, `d`, `e`) learned on full development only; evaluate the 5 frozen Phase 06 shortlist patterns per project on the locked test set without backfilling or selecting replacements.",
        "- **RQ3 (Review Effort):** Fixed `M5_RandomForest` test predictions under 20% eligible positive LOC budget, whole-module stop-before-overflow, ascending `row_id` tie-break, 101 grid points, and 1,000-permutation random baseline (`seed=42`).",
        "- **Uncertainty:** 1,000 paired group-bootstrap draws (`seed=42`) over test `group_id`s with multiplicity; conditional on fitted pipelines and these projects.",
    ]
    rat_path.parent.mkdir(parents=True, exist_ok=True)
    rat_path.write_text("\n".join(rat_lines) + "\n", encoding="utf-8")

    return {
        "freeze_path": str(cfg_path),
        "rationale_path": str(rat_path),
        "freeze_sha256": freeze_sha,
    }


def _study_record_path(paths: ResearchPaths) -> Path:
    return paths.runs_dir / STUDY_RECORD_FILENAME


def _acquire_eval_lock(paths: ResearchPaths) -> Path:
    paths.runs_dir.mkdir(parents=True, exist_ok=True)
    lock_path = paths.runs_dir / LOCK_FILENAME
    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"pid={os.getpid()} utc={_utc_now()}\n".encode())
        os.close(fd)
    except FileExistsError as exc:
        raise RuntimeError(f"Exclusive Phase 11 evaluation lock already held: {lock_path}") from exc
    return lock_path


def _load_dataset_split_rows(
    paths: ResearchPaths,
    ds_id: str,
    feature_allowlist: list[str],
    assignments: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load ARFF rows and partition cleanly into development and final_holdout_LOCKED lists."""
    arff_path = _raw_arff_path(paths, ds_id)
    parsed = parse_arff(arff_path.read_bytes(), source_name=str(arff_path))
    attr_names = [a.name for a in parsed.attributes]
    by_src = _index_assignments_by_source(assignments)
    dev_rows: list[dict[str, Any]] = []
    holdout_rows: list[dict[str, Any]] = []
    for idx, raw_tuple in enumerate(parsed.rows):
        raw_row = dict(zip(attr_names, raw_tuple, strict=True))
        if (idx + 1) in by_src:
            row_id, info = by_src[idx + 1]
        else:
            row_id = f"{ds_id}_{idx}"
            if row_id not in assignments:
                raise ValueError(f"{ds_id}: missing assignment for {row_id}")
            info = assignments[row_id]
        target = normalize_target_label(raw_row["defects"])
        if target is None:
            raise ValueError(f"{ds_id}: invalid target at {row_id}")
        entry: dict[str, Any] = {
            "row_id": row_id,
            "group_id": info["group_id"],
            "target": int(target),
        }
        for col in feature_allowlist:
            val = raw_row.get(col)
            entry[col] = None if val in (None, "?", "") else float(val)
        if info["partition"] == "development":
            dev_rows.append(entry)
        elif info["partition"] == "final_holdout_LOCKED":
            holdout_rows.append(entry)
        else:
            raise ValueError(f"{ds_id}: invalid partition {info['partition']}")
    if len(dev_rows) + len(holdout_rows) != len(assignments):
        raise ValueError(f"{ds_id}: row count mismatch against primary assignments")
    return dev_rows, holdout_rows


def _paired_group_bootstrap(
    *,
    dataset_id: str,
    selected_model_id: str,
    preds_by_model: dict[str, list[dict[str, Any]]],
    effort_eligible_rows: list[dict[str, Any]],
    budget_fraction: float,
    n_draws: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Run paired group bootstrap on saved test predictions (1,000 draws)."""
    rng = np.random.default_rng(seed)
    m5_rows = preds_by_model[selected_model_id]
    m0_rows = preds_by_model["M0_DummyPrior"]

    # Index rows by group_id
    by_group_m5: dict[str, list[dict[str, Any]]] = {}
    by_group_m0: dict[str, list[dict[str, Any]]] = {}
    for r in m5_rows:
        by_group_m5.setdefault(str(r["group_id"]), []).append(r)
    for r in m0_rows:
        by_group_m0.setdefault(str(r["group_id"]), []).append(r)

    elig_by_group: dict[str, list[dict[str, Any]]] = {}
    for r in effort_eligible_rows:
        elig_by_group.setdefault(str(r["group_id"]), []).append(r)

    group_ids = sorted(by_group_m5.keys())
    n_groups = len(group_ids)

    # Point estimates on full test set
    y_true_full = np.array([int(r["true_target"]) for r in m5_rows], dtype=np.int64)
    y_score_m5 = np.array([float(r["positive_score"]) for r in m5_rows], dtype=np.float64)
    y_score_m0 = np.array([float(r["positive_score"]) for r in m0_rows], dtype=np.float64)
    m5_ap_pt = compute_classification_metrics(y_true_full, np.zeros_like(y_true_full), y_score_m5)["average_precision"]
    m0_ap_pt = compute_classification_metrics(y_true_full, np.zeros_like(y_true_full), y_score_m0)["average_precision"]

    tot_loc_full = sum(float(r["loc"]) for r in effort_eligible_rows)
    tot_pos_full = sum(int(r["target"]) for r in effort_eligible_rows)
    rf_loc_pt = evaluate_prefix_budget(
        rank_policy_rows(effort_eligible_rows, "rf_score_per_loc"),
        budget_fraction * tot_loc_full,
        tot_pos_full,
    )["recall_at_budget"]
    sf_pt = evaluate_prefix_budget(
        rank_policy_rows(effort_eligible_rows, "smallest_first"),
        budget_fraction * tot_loc_full,
        tot_pos_full,
    )["recall_at_budget"]

    samples: dict[str, list[float]] = {
        "m5_average_precision": [],
        "dummy_average_precision": [],
        "selected_minus_dummy_ap": [],
        "rf_score_per_loc_recall_20": [],
        "smallest_first_recall_20": [],
        "rf_score_per_loc_minus_smallest_first_recall_at_20pct": [],
    }
    invalid_reasons: dict[str, int] = {}

    for _ in range(n_draws):
        drawn_indices = rng.integers(0, n_groups, size=n_groups)
        b_m5: list[dict[str, Any]] = []
        b_m0: list[dict[str, Any]] = []
        b_elig: list[dict[str, Any]] = []
        for copy_idx, g_idx in enumerate(drawn_indices):
            gid = group_ids[int(g_idx)]
            b_m5.extend(by_group_m5[gid])
            b_m0.extend(by_group_m0[gid])
            for r in elig_by_group.get(gid, []):
                b_elig.append(
                    {
                        **r,
                        # Stable copy tie-break preserves group multiplicity determinism
                        "row_id": f"{r['row_id']}#c{copy_idx:05d}",
                    }
                )

        yt = np.array([int(r["true_target"]) for r in b_m5], dtype=np.int64)
        n_pos = int(np.sum(yt == 1))
        if n_pos == 0:
            invalid_reasons["zero_positives_in_ap_draw"] = invalid_reasons.get("zero_positives_in_ap_draw", 0) + 1
        else:
            s5 = np.array([float(r["positive_score"]) for r in b_m5], dtype=np.float64)
            s0 = np.array([float(r["positive_score"]) for r in b_m0], dtype=np.float64)
            ap5 = float(compute_classification_metrics(yt, np.zeros_like(yt), s5)["average_precision"])
            ap0 = float(compute_classification_metrics(yt, np.zeros_like(yt), s0)["average_precision"])
            samples["m5_average_precision"].append(ap5)
            samples["dummy_average_precision"].append(ap0)
            samples["selected_minus_dummy_ap"].append(ap5 - ap0)

        elig_pos = sum(int(r["target"]) for r in b_elig)
        elig_loc = sum(float(r["loc"]) for r in b_elig)
        if elig_pos <= 0 or elig_loc <= 0:
            invalid_reasons["zero_eligible_positives_in_effort_draw"] = (
                invalid_reasons.get("zero_eligible_positives_in_effort_draw", 0) + 1
            )
        else:
            rec_rf = float(
                evaluate_prefix_budget(
                    rank_policy_rows(b_elig, "rf_score_per_loc"),
                    budget_fraction * elig_loc,
                    elig_pos,
                )["recall_at_budget"]
            )
            rec_sf = float(
                evaluate_prefix_budget(
                    rank_policy_rows(b_elig, "smallest_first"),
                    budget_fraction * elig_loc,
                    elig_pos,
                )["recall_at_budget"]
            )
            samples["rf_score_per_loc_recall_20"].append(rec_rf)
            samples["smallest_first_recall_20"].append(rec_sf)
            samples["rf_score_per_loc_minus_smallest_first_recall_at_20pct"].append(rec_rf - rec_sf)

    point_map = {
        "m5_average_precision": m5_ap_pt,
        "dummy_average_precision": m0_ap_pt,
        "selected_minus_dummy_ap": (m5_ap_pt - m0_ap_pt) if (m5_ap_pt is not None and m0_ap_pt is not None) else None,
        "rf_score_per_loc_recall_20": rf_loc_pt,
        "smallest_first_recall_20": sf_pt,
        "rf_score_per_loc_minus_smallest_first_recall_at_20pct": (
            (rf_loc_pt - sf_pt) if (rf_loc_pt is not None and sf_pt is not None) else None
        ),
    }
    reason_str = json.dumps(invalid_reasons, sort_keys=True) if invalid_reasons else "none"
    summary_rows: list[dict[str, Any]] = []
    for metric_name, vals in samples.items():
        arr = np.array(vals, dtype=np.float64)
        ci_low = float(np.percentile(arr, 2.5)) if len(arr) > 0 else None
        ci_high = float(np.percentile(arr, 97.5)) if len(arr) > 0 else None
        summary_rows.append(
            {
                "dataset_id": dataset_id,
                "metric_name": metric_name,
                "point_estimate": point_map[metric_name],
                "ci_low_95": ci_low,
                "ci_high_95": ci_high,
                "attempted_draws": n_draws,
                "valid_draws": len(vals),
                "invalid_reasons": reason_str,
            }
        )
    return summary_rows


def _evaluate_single_project(
    *,
    paths: ResearchPaths,
    freeze_cfg: dict[str, Any],
    ds_id: str,
    out_dir: Path,
    verify_upstream_md5: bool,
) -> dict[str, Any]:
    ds_cfg = freeze_cfg["datasets"][ds_id]
    verify_dataset(ds_id, paths=paths, verify_upstream_md5=verify_upstream_md5)
    primary_csv = _primary_split_path(paths, ds_id)
    assignments = _read_primary_assignments(primary_csv)
    _verify_split_disjointness(assignments, ds_id)

    feature_allowlist = list(freeze_cfg["feature_allowlist"])
    dev_rows, holdout_rows = _load_dataset_split_rows(paths, ds_id, feature_allowlist, assignments)
    if len(dev_rows) != ds_cfg["dev_row_count"] or len(holdout_rows) != ds_cfg["holdout_row_count"]:
        raise ValueError(f"{ds_id}: loaded row counts disagree with freeze config")

    ds_out = out_dir / ds_id
    ds_out.mkdir(parents=True, exist_ok=True)

    # --- RQ1: Fit 7 models on full development only, persist predictions BEFORE label-join metrics ---
    x_dev_df = np.array(
        [[np.nan if r[c] is None else float(r[c]) for c in feature_allowlist] for r in dev_rows],
        dtype=np.float64,
    )
    y_dev = np.array([int(r["target"]) for r in dev_rows], dtype=np.int64)
    x_test_df = np.array(
        [[np.nan if r[c] is None else float(r[c]) for c in feature_allowlist] for r in holdout_rows],
        dtype=np.float64,
    )
    y_test_map = {str(r["row_id"]): int(r["target"]) for r in holdout_rows}

    pred_rows: list[dict[str, Any]] = []
    preds_by_model: dict[str, list[dict[str, Any]]] = {}
    fit_times: dict[str, float] = {}
    pred_times: dict[str, float] = {}

    for spec in MODEL_SPECS:
        t0 = time.perf_counter()
        prep = build_fold_preprocessor(spec.requires_scaling)
        x_dev_t = prep.fit_transform(x_dev_df, y_dev)
        estimator = spec.factory()
        estimator.fit(x_dev_t, y_dev)
        fit_times[spec.model_id] = time.perf_counter() - t0

        t1 = time.perf_counter()
        x_test_t = prep.transform(x_test_df)
        y_pred = estimator.predict(x_test_t)
        score_type = spec.score_type
        scores = extract_positive_score(estimator, x_test_t, score_type)
        pred_times[spec.model_id] = time.perf_counter() - t1

        model_rows: list[dict[str, Any]] = []
        for idx, h_row in enumerate(holdout_rows):
            rec = {
                "dataset_id": ds_id,
                "row_id": str(h_row["row_id"]),
                "group_id": str(h_row["group_id"]),
                "model_id": spec.model_id,
                "pred_target": int(y_pred[idx]),
                "positive_score": repr(float(scores[idx])),
                "score_type": score_type,
            }
            pred_rows.append(rec)
            model_rows.append({**rec, "positive_score": float(scores[idx]), "true_target": y_test_map[str(rec["row_id"])]})
        preds_by_model[spec.model_id] = model_rows

    # Persist predictions before computing outcome metrics
    pred_csv = ds_out / "final_predictions.csv"
    with pred_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["dataset_id", "row_id", "group_id", "model_id", "pred_target", "positive_score", "score_type"],
        )
        w.writeheader()
        w.writerows(pred_rows)

    # Label join & RQ1 metrics/curves
    selected_model_id = str(ds_cfg["selected_model_id"])
    metric_rows: list[dict[str, Any]] = []
    pr_rows: list[dict[str, Any]] = []
    roc_rows: list[dict[str, Any]] = []
    for spec in MODEL_SPECS:
        m_rows = preds_by_model[spec.model_id]
        yt = np.array([y_test_map[str(r["row_id"])] for r in m_rows], dtype=np.int64)
        yp = np.array([int(r["pred_target"]) for r in m_rows], dtype=np.int64)
        ys = np.array([float(r["positive_score"]) for r in m_rows], dtype=np.float64)
        m = compute_classification_metrics(yt, yp, ys)
        metric_rows.append(
            {
                "dataset_id": ds_id,
                "model_id": spec.model_id,
                "display_name": spec.display_name,
                "score_type": str(m_rows[0]["score_type"]),
                "is_selected_model": spec.model_id == selected_model_id,
                "n_samples": m["n_samples"],
                "positive_count": m["positive_count"],
                "negative_count": m["negative_count"],
                "positive_prevalence": m["positive_prevalence"],
                "tp": m["tp"],
                "fp": m["fp"],
                "tn": m["tn"],
                "fn": m["fn"],
                "average_precision": m["average_precision"],
                "roc_auc": m["roc_auc"],
                "accuracy": m["accuracy"],
                "balanced_accuracy": m["balanced_accuracy"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "mcc": m["mcc"],
                "fit_time_s": round(fit_times[spec.model_id], 6),
                "pred_time_s": round(pred_times[spec.model_id], 6),
            }
        )
        pr_pts, roc_pts = compute_curve_points(yt, ys)
        for idx_p, pt in enumerate(pr_pts):
            pr_rows.append(
                {
                    "dataset_id": ds_id,
                    "model_id": spec.model_id,
                    "curve_type": "pr",
                    "point_index": idx_p,
                    "x_val": pt["recall"],
                    "y_val": pt["precision"],
                }
            )
        for idx_r, pt in enumerate(roc_pts):
            roc_rows.append(
                {
                    "dataset_id": ds_id,
                    "model_id": spec.model_id,
                    "curve_type": "roc",
                    "point_index": idx_r,
                    "x_val": pt["fpr"],
                    "y_val": pt["tpr"],
                }
            )

    with (ds_out / "final_model_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(metric_rows[0].keys()))
        w.writeheader()
        w.writerows(metric_rows)
    with (ds_out / "final_pr_curves.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["dataset_id", "model_id", "curve_type", "point_index", "x_val", "y_val"])
        w.writeheader()
        w.writerows(pr_rows)
    with (ds_out / "final_roc_curves.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["dataset_id", "model_id", "curve_type", "point_index", "x_val", "y_val"])
        w.writeheader()
        w.writerows(roc_rows)

    # --- RQ2: Refit tertiles & mine on full development only, evaluate frozen 5 shortlist patterns ---
    rq2_cfg = freeze_cfg["rq2"]
    rule_features = list(rq2_cfg["features"])
    bin_specs = {
        feat: fit_fold_tertiles([r.get(feat) for r in dev_rows], feat)
        for feat in rule_features
    }
    edge_rows = [
        {
            "dataset_id": ds_id,
            "feature_name": spec.feature_name,
            "mode": spec.mode,
            "cut_q33": spec.cut_points[0] if len(spec.cut_points) >= 1 else None,
            "cut_q67": spec.cut_points[1] if len(spec.cut_points) >= 2 else None,
            "train_min": spec.train_min,
            "train_max": spec.train_max,
        }
        for spec in bin_specs.values()
    ]
    with (ds_out / "final_rule_edges.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(edge_rows[0].keys()))
        w.writeheader()
        w.writerows(edge_rows)

    dev_pred_tx = [
        frozenset(f"{feat}={bin_specs[feat].assign_label(r.get(feat))}" for feat in rule_features)
        for r in dev_rows
    ]
    dev_full_tx = [
        tx | frozenset({"defects=1" if int(r["target"]) == 1 else "defects=0"})
        for tx, r in zip(dev_pred_tx, dev_rows, strict=True)
    ]
    dev_targets = [int(r["target"]) for r in dev_rows]
    dev_groups = [str(r["group_id"]) for r in dev_rows]

    test_pred_tx = [
        frozenset(f"{feat}={bin_specs[feat].assign_label(r.get(feat))}" for feat in rule_features)
        for r in holdout_rows
    ]
    test_targets = [int(r["target"]) for r in holdout_rows]
    test_groups = [str(r["group_id"]) for r in holdout_rows]

    eff_min_count = max(
        int(rq2_cfg["min_joint_count"]),
        int(np.ceil(float(rq2_cfg["min_support"]) * len(dev_rows))),
    )
    ap_items = mine_apriori(dev_full_tx, min_count=eff_min_count)
    fp_items = mine_fpgrowth(dev_full_tx, min_count=eff_min_count)
    ex_items = exhaustive_count_frequent_itemsets(dev_full_tx, min_count=eff_min_count)
    if ap_items != fp_items or ap_items != ex_items:
        raise AssertionError(f"{ds_id}: Phase 11 full-dev itemset parity failure")

    # Map symbolic pattern_id -> qualifying antecedent in full dev
    qualifying_by_pattern: dict[str, tuple[frozenset[str], dict[str, Any]]] = {}
    for full_set in ap_items:
        if "defects=1" not in full_set:
            continue
        ant_set = frozenset(i for i in full_set if i != "defects=1")
        if len(ant_set) == 0:
            continue
        pid = _pattern_id(ant_set)
        tr_stats = _eval_rule_on_cohort(ant_set, dev_pred_tx, dev_targets, dev_groups)
        if (
            tr_stats["count_x_and_defective"] >= eff_min_count
            and tr_stats["confidence"] is not None
            and tr_stats["confidence"] >= float(rq2_cfg["min_confidence"])
            and tr_stats["lift"] is not None
            and tr_stats["lift"] > float(rq2_cfg.get("min_lift_exclusive", rq2_cfg.get("min_lift", 1.0)))
        ):
            qualifying_by_pattern[pid] = (ant_set, tr_stats)

    rule_result_rows: list[dict[str, Any]] = []
    for f_rule in ds_cfg["frozen_shortlist_patterns"]:
        pid = str(f_rule["pattern_id"])
        rank = int(f_rule["shortlist_rank"])
        if pid not in qualifying_by_pattern:
            rule_result_rows.append(
                {
                    "dataset_id": ds_id,
                    "shortlist_rank": rank,
                    "pattern_id": pid,
                    "exact_rule_id": None,
                    "status": "failed_full_dev_threshold",
                    "status_reason": "Pattern did not meet full-development support/confidence/lift thresholds",
                    "dev_count_x": None,
                    "dev_count_x_pos": None,
                    "dev_confidence": None,
                    "dev_lift": None,
                    "test_n": len(test_pred_tx),
                    "test_positives": sum(test_targets),
                    "test_count_x": None,
                    "test_count_x_pos": None,
                    "test_coverage": None,
                    "test_support": None,
                    "test_confidence": None,
                    "test_lift": None,
                    "test_largest_group_frac": None,
                    "test_undefined_reason": "skipped_failed_dev_threshold",
                }
            )
            continue

        ant_set, tr_stats = qualifying_by_pattern[pid]
        te_stats = _eval_rule_on_cohort(ant_set, test_pred_tx, test_targets, test_groups)
        rule_result_rows.append(
            {
                "dataset_id": ds_id,
                "shortlist_rank": rank,
                "pattern_id": pid,
                "exact_rule_id": _exact_rule_id(ant_set, bin_specs),
                "status": "evaluated",
                "status_reason": "none",
                "dev_count_x": tr_stats["count_x"],
                "dev_count_x_pos": tr_stats["count_x_and_defective"],
                "dev_confidence": tr_stats["confidence"],
                "dev_lift": tr_stats["lift"],
                "test_n": te_stats["cohort_n"],
                "test_positives": te_stats["cohort_positives"],
                "test_count_x": te_stats["count_x"],
                "test_count_x_pos": te_stats["count_x_and_defective"],
                "test_coverage": te_stats["coverage"],
                "test_support": te_stats["joint_support"],
                "test_confidence": te_stats["confidence"],
                "test_lift": te_stats["lift"],
                "test_largest_group_frac": te_stats["largest_group_fraction"],
                "test_undefined_reason": te_stats["undefined_reason"],
            }
        )

    with (ds_out / "final_rule_results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rule_result_rows[0].keys()))
        w.writeheader()
        w.writerows(rule_result_rows)

    # --- RQ3: Effort evaluation on fixed M5 test predictions ---
    rq3_cfg = freeze_cfg["rq3"]
    budget_fraction = float(rq3_cfg["budget_fraction"])
    m5_pred_map = {str(r["row_id"]): float(r["positive_score"]) for r in preds_by_model[selected_model_id]}

    eligible_rows: list[dict[str, Any]] = []
    excluded_loc_count = 0
    for h_row in holdout_rows:
        loc_val = h_row.get("loc")
        if loc_val is None or not np.isfinite(float(loc_val)) or float(loc_val) <= 0.0:
            excluded_loc_count += 1
            continue
        eligible_rows.append(
            {
                "row_id": str(h_row["row_id"]),
                "group_id": str(h_row["group_id"]),
                "target": int(h_row["target"]),
                "loc": float(loc_val),
                "rf_score": m5_pred_map[str(h_row["row_id"])],
            }
        )
    eligible_rows.sort(key=lambda r: str(r["row_id"]))
    total_elig_loc = sum(float(r["loc"]) for r in eligible_rows)
    total_elig_pos = sum(int(r["target"]) for r in eligible_rows)
    budget_loc = budget_fraction * total_elig_loc
    budget_grid = np.round(np.arange(0.0, 1.01, 0.01), 2)

    effort_summary_rows: list[dict[str, Any]] = []
    effort_curve_rows: list[dict[str, Any]] = []
    for policy in rq3_cfg["deterministic_policies"]:
        ordered = rank_policy_rows(eligible_rows, policy)
        at20 = evaluate_prefix_budget(ordered, budget_loc, total_elig_pos)
        curve = evaluate_prefix_curve_on_grid(ordered, total_elig_loc, total_elig_pos, budget_grid)
        effort_summary_rows.append(
            {
                "dataset_id": ds_id,
                "policy": policy,
                "eligible_modules": len(eligible_rows),
                "excluded_nonpositive_loc": excluded_loc_count,
                "eligible_loc": total_elig_loc,
                "budget_loc": budget_loc,
                "eligible_defective_modules": total_elig_pos,
                "modules_reviewed": at20["modules_reviewed"],
                "spent_loc": at20["spent_loc"],
                "found_defective_modules": at20["found_defective_modules"],
                "recall_at_20pct_loc": at20["recall_at_budget"],
            }
        )
        for frac, rec_val in zip(budget_grid, curve, strict=True):
            effort_curve_rows.append(
                {
                    "dataset_id": ds_id,
                    "policy": policy,
                    "loc_fraction": float(frac),
                    "recall": rec_val,
                }
            )

    # Random baseline (1,000 permutations)
    locs_arr = np.array([float(r["loc"]) for r in eligible_rows], dtype=np.float64)
    tgts_arr = np.array([int(r["target"]) for r in eligible_rows], dtype=np.int64)
    rand_res = evaluate_random_permutations_on_grid(
        locs_arr=locs_arr,
        tgts_arr=tgts_arr,
        total_loc=total_elig_loc,
        total_positives=total_elig_pos,
        budget_fractions=budget_grid,
        n_perms=int(rq3_cfg["random_permutations"]),
        seed=int(rq3_cfg["random_seed"]),
        focus_idx=20,
    )
    n_perms = int(rq3_cfg["random_permutations"])
    effort_summary_rows.append(
        {
            "dataset_id": ds_id,
            "policy": "random_baseline",
            "eligible_modules": len(eligible_rows),
            "excluded_nonpositive_loc": excluded_loc_count,
            "eligible_loc": total_elig_loc,
            "budget_loc": budget_loc,
            "eligible_defective_modules": total_elig_pos,
            "modules_reviewed": round(float(np.mean(rand_res["focus_reviewed"]))),
            "spent_loc": float(np.mean(rand_res["focus_spent"])),
            "found_defective_modules": float(rand_res["perm_found_sum"][20] / n_perms),
            "recall_at_20pct_loc": float(rand_res["mean_curve"][20]),
        }
    )
    rand_detail_rows: list[dict[str, Any]] = []
    for idx_g, frac in enumerate(budget_grid):
        effort_curve_rows.append(
            {
                "dataset_id": ds_id,
                "policy": "random_baseline",
                "loc_fraction": float(frac),
                "recall": float(rand_res["mean_curve"][idx_g]),
            }
        )
        rand_detail_rows.append(
            {
                "dataset_id": ds_id,
                "loc_fraction": float(frac),
                "n_permutations": n_perms,
                "eligible_defective_modules": total_elig_pos,
                "perm_found_sum": int(rand_res["perm_found_sum"][idx_g]),
                "mean_recall": float(rand_res["mean_curve"][idx_g]),
                "empirical_min_recall": float(rand_res["min_curve"][idx_g]),
                "empirical_max_recall": float(rand_res["max_curve"][idx_g]),
            }
        )

    with (ds_out / "final_effort_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(effort_summary_rows[0].keys()))
        w.writeheader()
        w.writerows(effort_summary_rows)
    with (ds_out / "final_effort_curves.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(effort_curve_rows[0].keys()))
        w.writeheader()
        w.writerows(effort_curve_rows)
    with (ds_out / "final_effort_random_details.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rand_detail_rows[0].keys()))
        w.writeheader()
        w.writerows(rand_detail_rows)

    # --- Uncertainty: Paired Group Bootstrap ---
    bs_cfg = freeze_cfg["uncertainty"]
    bootstrap_rows = _paired_group_bootstrap(
        dataset_id=ds_id,
        selected_model_id=selected_model_id,
        preds_by_model=preds_by_model,
        effort_eligible_rows=eligible_rows,
        budget_fraction=budget_fraction,
        n_draws=int(bs_cfg["n_draws"]),
        seed=int(bs_cfg["seed"]),
    )
    with (ds_out / "final_bootstrap_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(bootstrap_rows[0].keys()))
        w.writeheader()
        w.writerows(bootstrap_rows)

    artifact_names = [
        "final_predictions.csv",
        "final_model_metrics.csv",
        "final_pr_curves.csv",
        "final_roc_curves.csv",
        "final_rule_edges.csv",
        "final_rule_results.csv",
        "final_effort_summary.csv",
        "final_effort_curves.csv",
        "final_effort_random_details.csv",
        "final_bootstrap_summary.csv",
    ]
    return {
        "dataset_id": ds_id,
        "predictions_count": len(pred_rows),
        "artifacts": {name: sha256_file(ds_out / name) for name in artifact_names},
    }


def finalize_evaluation(
    *,
    freeze_path: Path,
    expected_freeze_sha256: str,
    confirm_unlock: str,
    run_id: str = "phase11-final-v1",
    paths: ResearchPaths | None = None,
    out_dir: Path | None = None,
    require_clean_git: bool = True,
    verify_upstream_md5: bool = True,
    record_study: bool = True,
) -> dict[str, Any]:
    """Execute the single authorized final holdout evaluation (or isolated reproduction)."""
    if confirm_unlock != CONFIRM_UNLOCK_TOKEN:
        raise PermissionError(
            f"Final holdout evaluation blocked: --confirm-unlock must equal {CONFIRM_UNLOCK_TOKEN!r}"
        )
    resolved = paths or ResearchPaths.default()
    actual_freeze_sha = sha256_file(freeze_path)
    if actual_freeze_sha.lower() != expected_freeze_sha256.lower():
        raise ValueError(
            f"Freeze SHA-256 mismatch: expected {expected_freeze_sha256}, actual {actual_freeze_sha}"
        )
    freeze_cfg = json.loads(freeze_path.read_text(encoding="utf-8"))
    if freeze_cfg.get("schema_version") != FREEZE_SCHEMA_VERSION:
        raise ValueError("Unsupported freeze schema_version")

    git_meta = _git_info(resolved.root.parent)
    if require_clean_git and git_meta["relevant_dirty"]:
        raise RuntimeError(
            f"Refusing evaluation with dirty relevant files: {git_meta['relevant_dirty']}"
        )

    target_out = out_dir or (resolved.runs_dir / run_id)
    if target_out.exists() and (
        (target_out / "final_manifest.json").exists()
        or (record_study and any(target_out.iterdir()))
    ):
        raise FileExistsError(f"Output directory already contains a completed or partial run: {target_out}")

    lock_path = _acquire_eval_lock(resolved) if record_study else None
    try:
        study_path = _study_record_path(resolved)
        study_record: dict[str, Any] = {}
        if record_study and study_path.exists():
            study_record = json.loads(study_path.read_text(encoding="utf-8"))
            existing_projects = study_record.get("projects", {})
            if existing_projects:
                statuses = {
                    ds: str(meta.get("status", "unknown"))
                    for ds, meta in existing_projects.items()
                }
                raise RuntimeError(
                    f"Study record already exists with prior attempt state {statuses}; fail-closed guard preserves history and blocks re-entry."
                )

        if record_study:
            attempts = list(study_record.get("attempts", []))
            attempts.append(
                {
                    "run_id": run_id,
                    "freeze_sha256": actual_freeze_sha,
                    "freeze_git_commit": git_meta["head"],
                    "started_at_utc": _utc_now(),
                    "status": "in_progress",
                }
            )
            study_record = {
                "schema_version": FINAL_RUN_SCHEMA_VERSION,
                "freeze_sha256": actual_freeze_sha,
                "freeze_git_commit": git_meta["head"],
                "projects": {},
                "attempts": attempts,
            }

        target_out.mkdir(parents=True, exist_ok=True)
        project_results: dict[str, Any] = {}
        for ds_id in ("kc1", "jm1"):
            if record_study:
                study_record["projects"][ds_id] = {
                    "status": "in_progress",
                    "run_id": run_id,
                    "started_at_utc": _utc_now(),
                }
                study_path.write_text(json.dumps(study_record, indent=2) + "\n", encoding="utf-8")

            try:
                res = _evaluate_single_project(
                    paths=resolved,
                    freeze_cfg=freeze_cfg,
                    ds_id=ds_id,
                    out_dir=target_out,
                    verify_upstream_md5=verify_upstream_md5,
                )
            except Exception as exc:
                if record_study:
                    study_record["projects"][ds_id] = {
                        "status": "failed",
                        "run_id": run_id,
                        "failed_at_utc": _utc_now(),
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                    study_record["attempts"][-1]["status"] = "failed"
                    study_record["attempts"][-1]["failed_project"] = ds_id
                    study_record["attempts"][-1]["failed_at_utc"] = _utc_now()
                    study_path.write_text(json.dumps(study_record, indent=2) + "\n", encoding="utf-8")
                raise
            project_results[ds_id] = res

            if record_study:
                study_record["projects"][ds_id] = {
                    "status": "completed",
                    "run_id": run_id,
                    "completed_at_utc": _utc_now(),
                    "predictions_count": res["predictions_count"],
                    "artifacts": res["artifacts"],
                }
                study_path.write_text(json.dumps(study_record, indent=2) + "\n", encoding="utf-8")

        if record_study:
            study_record["attempts"][-1]["status"] = "completed"
            study_record["attempts"][-1]["completed_at_utc"] = _utc_now()
            study_path.write_text(json.dumps(study_record, indent=2) + "\n", encoding="utf-8")

        manifest = {
            "schema_version": FINAL_RUN_SCHEMA_VERSION,
            "run_id": run_id,
            "status": "completed",
            "evidence_scope": "final_holdout",
            "created_at_utc": _utc_now(),
            "freeze_sha256": actual_freeze_sha,
            "freeze_git_commit": git_meta["head"],
            "branch": git_meta["branch"],
            "dependencies": freeze_cfg["dependencies"],
            "datasets": project_results,
        }
        manifest_path = target_out / "final_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return manifest
    finally:
        if lock_path is not None and lock_path.exists():
            lock_path.unlink()


EXPECTED_FINAL_ARTIFACTS = {
    "final_predictions.csv",
    "final_model_metrics.csv",
    "final_pr_curves.csv",
    "final_roc_curves.csv",
    "final_rule_edges.csv",
    "final_rule_results.csv",
    "final_effort_summary.csv",
    "final_effort_curves.csv",
    "final_effort_random_details.csv",
    "final_bootstrap_summary.csv",
}
EXPECTED_FINAL_MODELS = {
    "M0_DummyPrior",
    "M1_DecisionTree",
    "M2_GaussianNB",
    "M3_KNN5",
    "M4_RBF_SVC",
    "M5_RandomForest",
    "M6_AdaBoost",
}
EXPECTED_FINAL_POLICIES = {
    "rf_score_per_loc",
    "rf_raw_score",
    "smallest_first",
    "largest_first",
    "random_baseline",
}


def verify_final_run(
    run_dir: Path,
    paths: ResearchPaths | None = None,
    tol: float = 1e-12,
    expected_freeze_sha256: str | None = None,
) -> dict[str, Any]:
    """Artifact-only verification of a Phase 11 final run without loading raw holdout data."""
    resolved = paths or ResearchPaths.default()
    manifest = json.loads((run_dir / "final_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != FINAL_RUN_SCHEMA_VERSION:
        raise AssertionError(f"Unsupported manifest schema_version: {manifest.get('schema_version')}")
    if manifest.get("status") != "completed":
        raise ValueError("final_manifest.json status is not completed")
    if manifest.get("evidence_scope") != "final_holdout":
        raise AssertionError("final_manifest.json evidence_scope must be 'final_holdout'")
    if expected_freeze_sha256 and str(manifest.get("freeze_sha256", "")).lower() != expected_freeze_sha256.lower():
        raise AssertionError("final_manifest.json freeze_sha256 mismatch")

    receipt_path = resolved.runs_dir / "phase11_freeze_receipt.json"
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text(encoding="utf-8-sig"))
        if not isinstance(receipt, dict) or not receipt.get("freeze_sha256"):
            raise AssertionError("phase11_freeze_receipt.json missing freeze_sha256")
        if manifest.get("freeze_sha256") != receipt.get("freeze_sha256"):
            raise AssertionError("final_manifest.json freeze_sha256 disagrees with phase11_freeze_receipt.json")

    datasets = manifest.get("datasets")
    if not isinstance(datasets, dict) or set(datasets.keys()) != {"kc1", "jm1"}:
        raise AssertionError(f"Manifest must contain exact datasets {{kc1, jm1}}, got {list(datasets.keys()) if isinstance(datasets, dict) else type(datasets)}")

    max_diff = 0.0
    total_predictions = 0
    for ds_id in ("kc1", "jm1"):
        ds_meta = datasets[ds_id]
        ds_dir = run_dir / ds_id
        art_map = ds_meta.get("artifacts", {})
        if set(art_map.keys()) != EXPECTED_FINAL_ARTIFACTS:
            raise AssertionError(f"{ds_id}: artifact set mismatch {set(art_map.keys()) ^ EXPECTED_FINAL_ARTIFACTS}")
        for rel, expected_sha in art_map.items():
            fpath = ds_dir / rel
            if not fpath.is_file():
                raise AssertionError(f"{ds_id}/{rel}: missing artifact file")
            actual = sha256_file(fpath)
            if actual != expected_sha:
                raise AssertionError(f"{ds_id}/{rel}: sha256 mismatch ({actual} != {expected_sha})")

        assignments = _read_primary_assignments(_primary_split_path(resolved, ds_id))
        dev_rows, holdout_rows, _, _ = _verify_split_disjointness(assignments, ds_id)

        preds_by_model: dict[str, list[dict[str, Any]]] = {}
        ds_pred_count = 0
        with (ds_dir / "final_predictions.csv").open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                rid = str(row["row_id"])
                if rid in dev_rows or rid not in holdout_rows:
                    raise AssertionError(f"{ds_id}: non-holdout row {rid} in final_predictions.csv")
                ds_pred_count += 1
                total_predictions += 1
                preds_by_model.setdefault(str(row["model_id"]), []).append(row)

        if int(ds_meta.get("predictions_count", -1)) != ds_pred_count:
            raise AssertionError(f"{ds_id}: predictions_count {ds_meta.get('predictions_count')} != {ds_pred_count}")
        if set(preds_by_model.keys()) != EXPECTED_FINAL_MODELS:
            raise AssertionError(f"{ds_id}: prediction models {set(preds_by_model.keys())} != {EXPECTED_FINAL_MODELS}")

        with (ds_dir / "final_model_metrics.csv").open("r", encoding="utf-8", newline="") as f:
            saved_metrics = {str(r["model_id"]): r for r in csv.DictReader(f)}
        if set(saved_metrics.keys()) != EXPECTED_FINAL_MODELS:
            raise AssertionError(f"{ds_id}: metric models {set(saved_metrics.keys())} != {EXPECTED_FINAL_MODELS}")

        for model_id, m_rows in preds_by_model.items():
            seen_ids = [str(r["row_id"]) for r in m_rows]
            if len(seen_ids) != len(set(seen_ids)):
                raise AssertionError(f"{ds_id}/{model_id}: duplicate row_id in final_predictions.csv")
            if set(seen_ids) != holdout_rows:
                raise AssertionError(f"{ds_id}/{model_id}: row_id set mismatch against holdout_rows")

            saved = saved_metrics[model_id]
            tp, fp, tn, fn = int(saved["tp"]), int(saved["fp"]), int(saved["tn"]), int(saved["fn"])
            n_samp = int(saved["n_samples"])
            pos_c = int(saved["positive_count"])
            neg_c = int(saved["negative_count"])
            if tp + fp + tn + fn != n_samp or n_samp != len(holdout_rows):
                raise AssertionError(f"{ds_id}/{model_id}: confusion total mismatch")
            if tp + fn != pos_c or fp + tn != neg_c:
                raise AssertionError(f"{ds_id}/{model_id}: class margin mismatch")

            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / (tp + fn) if (tp + fn) else 0.0
            f1_v = (2.0 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
            acc = (tp + tn) / n_samp if n_samp else 0.0
            spec = tn / (tn + fp) if (tn + fp) else 0.0
            bacc = 0.5 * (rec + spec)
            denom = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
            mcc = ((tp * tn - fp * fn) / denom) if denom > 0 else 0.0
            round_bound = 5e-7 + tol
            for k, calc in (
                ("precision", prec),
                ("recall", rec),
                ("f1", f1_v),
                ("accuracy", acc),
                ("balanced_accuracy", bacc),
                ("mcc", mcc),
            ):
                diff = abs(float(saved[k]) - calc)
                max_diff = max(max_diff, diff)
                if diff > round_bound:
                    raise AssertionError(f"{ds_id}/{model_id}/{k}: diff={diff} > {round_bound}")

        # Effort 20% point == curve at 0.20 + all 5 policies + 101 grid points
        with (ds_dir / "final_effort_summary.csv").open("r", encoding="utf-8", newline="") as f:
            eff_sum = {str(r["policy"]): r for r in csv.DictReader(f)}
        if set(eff_sum.keys()) != EXPECTED_FINAL_POLICIES:
            raise AssertionError(f"{ds_id}: effort policies {set(eff_sum.keys())} != {EXPECTED_FINAL_POLICIES}")
        with (ds_dir / "final_effort_curves.csv").open("r", encoding="utf-8", newline="") as f:
            curve_rows = list(csv.DictReader(f))
        if len(curve_rows) != 505:
            raise AssertionError(f"{ds_id}: expected 505 effort curve rows, got {len(curve_rows)}")
        eff_c20 = {
            str(r["policy"]): r
            for r in curve_rows
            if abs(float(r["loc_fraction"]) - 0.20) < 1e-9
        }
        for pol, s_row in eff_sum.items():
            diff = abs(float(s_row["recall_at_20pct_loc"]) - float(eff_c20[pol]["recall"]))
            max_diff = max(max_diff, diff)
            if diff > tol:
                raise AssertionError(f"{ds_id}/effort/{pol}: 20% summary vs curve diff {diff}")

        with (ds_dir / "final_rule_results.csv").open("r", encoding="utf-8", newline="") as f:
            rule_rows = list(csv.DictReader(f))
        for rr in rule_rows:
            if int(rr["test_n"]) != len(holdout_rows):
                raise AssertionError(f"{ds_id}/rules: test_n {rr['test_n']} != {len(holdout_rows)}")
            if rr["status"] == "evaluated" and int(rr["test_count_x"] or 0) > 0:
                tcx = int(rr["test_count_x"])
                tcxp = int(rr["test_count_x_pos"])
                tp_r = int(rr["test_positives"])
                conf_calc = tcxp / tcx
                lift_calc = conf_calc / (tp_r / len(holdout_rows))
                if abs(float(rr["test_confidence"]) - conf_calc) > 1e-9:
                    raise AssertionError(f"{ds_id}/rules: confidence arithmetic mismatch")
                if abs(float(rr["test_lift"]) - lift_calc) > 1e-9:
                    raise AssertionError(f"{ds_id}/rules: lift arithmetic mismatch")

        with (ds_dir / "final_bootstrap_summary.csv").open("r", encoding="utf-8", newline="") as f:
            for br in csv.DictReader(f):
                att = int(br["attempted_draws"])
                val = int(br["valid_draws"])
                if val < 0 or val > att:
                    raise AssertionError(f"{ds_id}/bootstrap: invalid draw counts {val}/{att}")

    return {"verified": True, "total_predictions": total_predictions, "max_abs_diff": max_diff, "tol": tol}


def reproduce_final_run(
    official_dir: Path,
    repro_dir: Path,
    freeze_path: Path,
    paths: ResearchPaths | None = None,
    verify_upstream_md5: bool = True,
    tol: float = 1e-12,
) -> dict[str, Any]:
    """Replay the frozen computation into repro_dir and compare all 10 CSVs against official_dir."""
    official_manifest = json.loads((official_dir / "final_manifest.json").read_text(encoding="utf-8"))
    if official_manifest.get("status") != "completed" or set(official_manifest.get("datasets", {}).keys()) != {"kc1", "jm1"}:
        raise ValueError("Official manifest must be completed with both kc1 and jm1 before reproduction")
    expected_sha = str(official_manifest["freeze_sha256"])
    actual_freeze_sha = sha256_file(freeze_path)
    if actual_freeze_sha.lower() != expected_sha.lower():
        raise ValueError(f"Freeze SHA-256 mismatch: {actual_freeze_sha} != {expected_sha}")
    finalize_evaluation(
        freeze_path=freeze_path,
        expected_freeze_sha256=expected_sha,
        confirm_unlock=CONFIRM_UNLOCK_TOKEN,
        run_id=repro_dir.name,
        paths=paths,
        out_dir=repro_dir,
        require_clean_git=False,
        verify_upstream_md5=verify_upstream_md5,
        record_study=False,
    )

    max_diff = 0.0
    for ds_id in ("kc1", "jm1"):
        for fname in (
            "final_predictions.csv",
            "final_pr_curves.csv",
            "final_roc_curves.csv",
            "final_rule_edges.csv",
            "final_rule_results.csv",
            "final_effort_summary.csv",
            "final_effort_curves.csv",
            "final_effort_random_details.csv",
            "final_bootstrap_summary.csv",
        ):
            with (official_dir / ds_id / fname).open("r", encoding="utf-8") as fa, (
                repro_dir / ds_id / fname
            ).open("r", encoding="utf-8") as fb:
                rows_a = list(csv.DictReader(fa))
                rows_b = list(csv.DictReader(fb))
            if rows_a != rows_b:
                raise AssertionError(f"Reproduction mismatch in {ds_id}/{fname}")

        with (official_dir / ds_id / "final_model_metrics.csv").open("r", encoding="utf-8") as fa, (
            repro_dir / ds_id / "final_model_metrics.csv"
        ).open("r", encoding="utf-8") as fb:
            ma = list(csv.DictReader(fa))
            mb = list(csv.DictReader(fb))
        for ra, rb in zip(ma, mb, strict=True):
            for k in ra:
                if k in ("fit_time_s", "pred_time_s"):
                    continue
                if ra[k] != rb[k]:
                    try:
                        d = abs(float(ra[k]) - float(rb[k]))
                        max_diff = max(max_diff, d)
                        if d > tol:
                            raise AssertionError(f"Reproduction numeric mismatch {ds_id}/{k}: {d}")
                    except ValueError as exc:
                        raise AssertionError(f"Reproduction mismatch {ds_id}/{k}: {ra[k]} vs {rb[k]}") from exc

    return {"reproduced": True, "max_abs_diff": max_diff, "tol": tol}
