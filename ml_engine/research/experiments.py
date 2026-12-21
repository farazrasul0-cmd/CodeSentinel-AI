"""Phase 05 comparative supervised learning and duplicate-aware evaluation engine."""

from __future__ import annotations

import csv
import json
import platform
import subprocess
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn

from ml_engine.research.data.acquisition import verify_dataset
from ml_engine.research.data.fingerprints import analyze_duplicates_and_conflicts
from ml_engine.research.data.loaders import parse_arff
from ml_engine.research.data.partitioning import default_protocol_path, load_protocol
from ml_engine.research.data.provenance import ResearchPaths, compute_sha256
from ml_engine.research.data.registry import get_dataset_spec
from ml_engine.research.data.validation import ValidatedRow, validate_dataset_rows
from ml_engine.research.metrics import (
    METRIC_KEYS,
    compute_classification_metrics,
    compute_curve_points,
    summarize_fold_metrics,
)
from ml_engine.research.models import (
    MODEL_SPECS,
    MODEL_TIE_ORDER,
    ModelSpec,
    extract_positive_score,
    get_model_config_snapshot,
)
from ml_engine.research.preprocessing import (
    build_fold_preprocessor,
    extract_feature_matrix,
)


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


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return compute_sha256(path.read_bytes())


def _load_development_inputs(
    dataset_id: str,
    paths: ResearchPaths,
    verify_upstream_md5: bool = True,
) -> tuple[
    dict[str, Any],
    list[ValidatedRow],
    dict[str, str],
    dict[str, dict[str, int]],
]:
    """Load strictly development-only rows and frozen fold assignments.

    Enforces programmatic holdout lock: raises AssertionError if any holdout row_id
    appears in any development fold assignment.
    """
    spec = get_dataset_spec(dataset_id)
    verification = verify_dataset(
        spec.dataset_id,
        paths=paths,
        verify_upstream_md5=verify_upstream_md5,
    )
    part_manifest_path = paths.manifests_dir / f"{spec.dataset_id}.partition.manifest.json"
    if not part_manifest_path.exists():
        raise FileNotFoundError(f"Partition manifest missing: {part_manifest_path}")
    part_manifest = json.loads(part_manifest_path.read_text(encoding="utf-8"))

    # Verify partition CSV checksums before loading
    for info in part_manifest["artifacts"].values():
        p = paths.root / Path(info["relative_path"]).relative_to("research")
        actual_sha = compute_sha256(p.read_bytes())
        if actual_sha != info["sha256"]:
            raise ValueError(f"Partition artifact checksum mismatch: {p}")

    arff = parse_arff(
        verification.raw_file_path.read_bytes(),
        source_name=str(verification.raw_file_path),
    )
    validation = validate_dataset_rows(arff, spec)
    fp_rows, _ = analyze_duplicates_and_conflicts(
        spec.dataset_id,
        validation.feature_names,
        validation.valid_rows,
    )
    group_by_row = {r.row_id: r.group_id for r in fp_rows}
    row_by_id = {r.row_id: r for r in validation.valid_rows}

    part_dir = paths.interim_dataset_dir(spec.dataset_id) / "partitions"
    primary_rows = list(csv.DictReader((part_dir / "primary_split.csv").open(encoding="utf-8")))
    dev_ids = {r["row_id"] for r in primary_rows if r["partition"] == "development"}
    holdout_ids = {r["row_id"] for r in primary_rows if r["partition"] == "final_holdout_LOCKED"}
    if not dev_ids.isdisjoint(holdout_ids):
        raise AssertionError("Holdout and development row_ids overlap")

    folds_by_protocol: dict[str, dict[str, int]] = {}
    for proto_key, fname in (
        ("group_cv", "dev_group_cv_folds.csv"),
        ("conventional_cv", "dev_conventional_cv_folds.csv"),
    ):
        fold_rows = list(csv.DictReader((part_dir / fname).open(encoding="utf-8")))
        assigned_ids = [r["row_id"] for r in fold_rows]
        if set(assigned_ids) & holdout_ids:
            raise AssertionError(
                f"Holdout leakage detected in {proto_key} assignments for {dataset_id}"
            )
        if set(assigned_ids) != dev_ids or len(assigned_ids) != len(dev_ids):
            raise AssertionError(
                f"Development row coverage mismatch in {proto_key} for {dataset_id}"
            )
        folds_by_protocol[proto_key] = {
            r["row_id"]: int(r["fold"]) for r in fold_rows
        }

    dev_validated = [row_by_id[r["row_id"]] for r in primary_rows if r["row_id"] in dev_ids]
    return part_manifest, dev_validated, group_by_row, folds_by_protocol


def _selection_sort_key(summary_row: dict[str, Any]) -> tuple[float, float, float, int]:
    """Predefined deterministic tie-breaker: AP -> F1 -> Recall -> MODEL_TIE_ORDER."""
    ap = float(summary_row["average_precision_mean"] or -1.0)
    f1 = float(summary_row["f1_mean"] or -1.0)
    rec = float(summary_row["recall_mean"] or -1.0)
    order = MODEL_TIE_ORDER[str(summary_row["model_id"])]
    return (-ap, -f1, -rec, order)


def _compute_error_analysis(
    oof_rows: list[dict[str, Any]],
    group_by_row: dict[str, str],
    dataset_id: str,
    candidate_model_id: str,
) -> dict[str, Any]:
    """Analyze development OOF errors under group_cv without holdout access."""
    ds_rows = [
        r
        for r in oof_rows
        if r["dataset_id"] == dataset_id and r["protocol_id"] == "group_cv"
    ]
    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    group_targets: dict[str, set[int]] = defaultdict(set)
    for r in ds_rows:
        by_model[r["model_id"]].append(r)
        group_targets[group_by_row[r["row_id"]]].add(int(r["true_target"]))

    conflicting_groups = {g for g, tset in group_targets.items() if len(tset) > 1}

    cand_rows = by_model[candidate_model_id]
    fps = [r for r in cand_rows if r["true_target"] == 0 and r["pred_target"] == 1]
    fns = [r for r in cand_rows if r["true_target"] == 1 and r["pred_target"] == 0]
    tps = [r for r in cand_rows if r["true_target"] == 1 and r["pred_target"] == 1]
    tns = [r for r in cand_rows if r["true_target"] == 0 and r["pred_target"] == 0]

    # Deterministic reproducible selection: highest score for FPs, lowest score for FNs
    fps_sorted = sorted(fps, key=lambda r: (-float(r["positive_score"]), r["row_id"]))
    fns_sorted = sorted(fns, key=lambda r: (float(r["positive_score"]), r["row_id"]))

    conflict_fps = sum(1 for r in fps if r["group_id"] in conflicting_groups)
    conflict_fns = sum(1 for r in fns if r["group_id"] in conflicting_groups)
    conflict_total = sum(1 for r in cand_rows if r["group_id"] in conflicting_groups)

    # Cross-model agreement on candidate's errors
    row_errors_across_models: dict[str, int] = defaultdict(int)
    for model_id, mrows in by_model.items():
        if model_id == "M0_DummyPrior":
            continue
        for r in mrows:
            if r["true_target"] != r["pred_target"]:
                row_errors_across_models[r["row_id"]] += 1

    shared_hard_misses = sum(
        1 for r in fns if row_errors_across_models[r["row_id"]] >= 5
    )

    return {
        "dataset_id": dataset_id,
        "candidate_model_id": candidate_model_id,
        "total_dev_rows": len(cand_rows),
        "counts": {"tp": len(tps), "fp": len(fps), "tn": len(tns), "fn": len(fns)},
        "conflicting_group_errors": {
            "rows_in_conflicting_groups": conflict_total,
            "fp_in_conflicting_groups": conflict_fps,
            "fn_in_conflicting_groups": conflict_fns,
        },
        "shared_misses_across_5plus_models": shared_hard_misses,
        "representative_high_confidence_fps": [
            {
                "row_id": r["row_id"],
                "group_id": r["group_id"],
                "fold": r["fold"],
                "positive_score": r["positive_score"],
                "in_conflicting_group": r["group_id"] in conflicting_groups,
            }
            for r in fps_sorted[:5]
        ],
        "representative_high_confidence_fns": [
            {
                "row_id": r["row_id"],
                "group_id": r["group_id"],
                "fold": r["fold"],
                "positive_score": r["positive_score"],
                "in_conflicting_group": r["group_id"] in conflicting_groups,
            }
            for r in fns_sorted[:5]
        ],
    }


def run_comparison_experiment(
    datasets: list[str],
    run_id: str,
    paths: ResearchPaths | None = None,
    protocol_path: Path | None = None,
    verify_upstream_md5: bool = True,
    models: tuple[ModelSpec, ...] = MODEL_SPECS,
) -> dict[str, Any]:
    """Execute the full Phase 05 development CV comparison and save immutable artifacts."""
    resolved_paths = paths or ResearchPaths.default()
    resolved_proto_path = protocol_path or default_protocol_path(resolved_paths)
    protocol = load_protocol(resolved_proto_path)
    proto_sha = compute_sha256(resolved_proto_path.read_bytes())

    run_dir = resolved_paths.runs_dir / run_id
    if run_dir.exists():
        raise FileExistsError(
            f"Run directory '{run_dir}' already exists. Refusing to overwrite completed run."
        )
    run_dir.mkdir(parents=True, exist_ok=False)

    model_snapshots = {spec.model_id: get_model_config_snapshot(spec) for spec in models}

    fold_metric_rows: list[dict[str, Any]] = []
    model_summary_rows: list[dict[str, Any]] = []
    confusion_rows: list[dict[str, Any]] = []
    timing_rows: list[dict[str, Any]] = []
    oof_rows: list[dict[str, Any]] = []
    leakage_subgroup_rows: list[dict[str, Any]] = []
    curve_data: dict[str, Any] = {}
    dataset_manifests: dict[str, Any] = {}
    error_analysis_by_dataset: dict[str, Any] = {}
    group_by_row_all: dict[str, str] = {}

    for dataset_id in datasets:
        part_manifest, dev_rows, group_by_row, folds_by_protocol = _load_development_inputs(
            dataset_id,
            resolved_paths,
            verify_upstream_md5=verify_upstream_md5,
        )
        group_by_row_all.update(group_by_row)
        dataset_manifests[dataset_id] = {
            "dataset_sha256": part_manifest["dataset_sha256"],
            "partition_manifest_sha256": compute_sha256(
                (resolved_paths.manifests_dir / f"{dataset_id}.partition.manifest.json").read_bytes()
            ),
            "dev_observations": len(dev_rows),
        }

        feature_count = len(part_manifest["feature_allowlist"])
        x_all = extract_feature_matrix(dev_rows, feature_count)
        y_all = np.asarray([r.target for r in dev_rows], dtype=np.int64)
        row_ids = [r.row_id for r in dev_rows]
        group_ids = [group_by_row[r.row_id] for r in dev_rows]

        for protocol_id in ("group_cv", "conventional_cv"):
            fold_map = folds_by_protocol[protocol_id]
            fold_assignments = np.asarray([fold_map[rid] for rid in row_ids], dtype=np.int64)
            unique_folds = sorted(set(fold_assignments.tolist()))

            for spec in models:
                snap = model_snapshots[spec.model_id]
                per_fold_records: list[dict[str, Any]] = []
                oof_y_true: list[int] = []
                oof_y_pred: list[int] = []
                oof_y_score: list[float] = []
                oof_overlap_flags: list[int] = []

                for fold_idx in unique_folds:
                    val_mask = fold_assignments == fold_idx
                    train_mask = ~val_mask

                    x_train, y_train = x_all[train_mask], y_all[train_mask]
                    x_val, y_val = x_all[val_mask], y_all[val_mask]
                    tr_groups = {g for g, m in zip(group_ids, train_mask, strict=True) if m}
                    va_groups = {g for g, m in zip(group_ids, val_mask, strict=True) if m}
                    shared_groups = tr_groups & va_groups

                    if protocol_id == "group_cv" and shared_groups:
                        raise AssertionError(
                            f"Group leakage in {dataset_id}/{protocol_id}/fold={fold_idx}: {len(shared_groups)}"
                        )

                    prep = build_fold_preprocessor(spec.requires_scaling)
                    est = spec.factory()

                    t0 = time.perf_counter()
                    x_train_t = prep.fit_transform(x_train, y_train)
                    est.fit(x_train_t, y_train)
                    fit_time_s = time.perf_counter() - t0

                    t1 = time.perf_counter()
                    x_val_t = prep.transform(x_val)
                    y_pred = np.asarray(est.predict(x_val_t), dtype=np.int64)
                    y_score = extract_positive_score(est, x_val_t, spec.score_type)
                    pred_time_s = time.perf_counter() - t1

                    m_dict = compute_classification_metrics(y_val, y_pred, y_score)
                    fold_rec = {
                        "run_id": run_id,
                        "dataset_id": dataset_id,
                        "protocol_id": protocol_id,
                        "model_id": spec.model_id,
                        "fold": fold_idx,
                        "train_obs": len(y_train),
                        "val_obs": len(y_val),
                        "train_groups": len(tr_groups),
                        "val_groups": len(va_groups),
                        "shared_groups": len(shared_groups),
                        "train_positives": int(np.sum(y_train == 1)),
                        "val_positives": int(np.sum(y_val == 1)),
                        "feature_count_after_prep": int(x_train_t.shape[1]),
                        "config_sha256": snap["config_sha256"],
                        "fit_time_s": round(fit_time_s, 6),
                        "pred_time_s": round(pred_time_s, 6),
                        "status": "completed",
                        **m_dict,
                    }
                    fold_metric_rows.append(fold_rec)
                    per_fold_records.append(fold_rec)

                    val_indices = np.where(val_mask)[0]
                    for local_i, global_i in enumerate(val_indices):
                        gid = group_ids[global_i]
                        overlap_flag = 1 if gid in tr_groups else 0
                        oof_rows.append(
                            {
                                "dataset_id": dataset_id,
                                "row_id": row_ids[global_i],
                                "group_id": gid,
                                "fold": fold_idx,
                                "model_id": spec.model_id,
                                "protocol_id": protocol_id,
                                "true_target": int(y_val[local_i]),
                                "pred_target": int(y_pred[local_i]),
                                "positive_score": round(float(y_score[local_i]), 8),
                                "score_type": spec.score_type,
                                "train_group_overlap": overlap_flag,
                                "run_id": run_id,
                            }
                        )
                        oof_y_true.append(int(y_val[local_i]))
                        oof_y_pred.append(int(y_pred[local_i]))
                        oof_y_score.append(float(y_score[local_i]))
                        oof_overlap_flags.append(overlap_flag)

                oof_y_arr = np.asarray(oof_y_true, dtype=np.int64)
                oof_pred_arr = np.asarray(oof_y_pred, dtype=np.int64)
                oof_score_arr = np.asarray(oof_y_score, dtype=np.float64)
                pooled_metrics = compute_classification_metrics(
                    oof_y_arr, oof_pred_arr, oof_score_arr
                )
                fold_summary = summarize_fold_metrics(per_fold_records)

                summary_row = {
                    "run_id": run_id,
                    "dataset_id": dataset_id,
                    "protocol_id": protocol_id,
                    "model_id": spec.model_id,
                    "display_name": spec.display_name,
                    "score_type": spec.score_type,
                    "positive_prevalence": pooled_metrics["positive_prevalence"],
                    **fold_summary,
                    "pooled_average_precision": pooled_metrics["average_precision"],
                    "pooled_roc_auc": pooled_metrics["roc_auc"],
                    "pooled_f1": pooled_metrics["f1"],
                    "pooled_precision": pooled_metrics["precision"],
                    "pooled_recall": pooled_metrics["recall"],
                    "pooled_mcc": pooled_metrics["mcc"],
                }
                model_summary_rows.append(summary_row)

                confusion_rows.append(
                    {
                        "run_id": run_id,
                        "dataset_id": dataset_id,
                        "protocol_id": protocol_id,
                        "model_id": spec.model_id,
                        "display_name": spec.display_name,
                        "total_val_samples": pooled_metrics["n_samples"],
                        "tp": pooled_metrics["tp"],
                        "fp": pooled_metrics["fp"],
                        "tn": pooled_metrics["tn"],
                        "fn": pooled_metrics["fn"],
                    }
                )
                timing_rows.append(
                    {
                        "run_id": run_id,
                        "dataset_id": dataset_id,
                        "protocol_id": protocol_id,
                        "model_id": spec.model_id,
                        "display_name": spec.display_name,
                        "mean_fit_time_s": fold_summary["mean_fit_time_s"],
                        "mean_pred_time_s": fold_summary["mean_pred_time_s"],
                        "total_fit_time_s": fold_summary["total_fit_time_s"],
                        "total_pred_time_s": fold_summary["total_pred_time_s"],
                    }
                )

                if protocol_id == "group_cv":
                    pr_pts, roc_pts = compute_curve_points(oof_y_arr, oof_score_arr)
                    curve_data[f"{dataset_id}:{spec.model_id}"] = {
                        "pr": pr_pts,
                        "roc": roc_pts,
                    }

                if protocol_id == "conventional_cv":
                    ov_arr = np.asarray(oof_overlap_flags, dtype=np.int64)
                    for sub_name, mask_val in (
                        ("in_training_group", 1),
                        ("absent_from_training_group", 0),
                    ):
                        sub_mask = ov_arr == mask_val
                        if np.any(sub_mask):
                            sub_m = compute_classification_metrics(
                                oof_y_arr[sub_mask],
                                oof_pred_arr[sub_mask],
                                oof_score_arr[sub_mask],
                            )
                        else:
                            sub_m = {
                                "n_samples": 0,
                                "positive_count": 0,
                                "negative_count": 0,
                                "positive_prevalence": 0.0,
                                "tp": 0,
                                "fp": 0,
                                "tn": 0,
                                "fn": 0,
                                "average_precision": None,
                                "roc_auc": None,
                                "accuracy": None,
                                "balanced_accuracy": None,
                                "precision": 0.0,
                                "recall": 0.0,
                                "f1": 0.0,
                                "mcc": 0.0,
                            }
                        leakage_subgroup_rows.append(
                            {
                                "dataset_id": dataset_id,
                                "model_id": spec.model_id,
                                "display_name": spec.display_name,
                                "subgroup": sub_name,
                                **sub_m,
                            }
                        )

    # Verify OOF uniqueness
    seen_oof_keys = {
        (r["dataset_id"], r["protocol_id"], r["model_id"], r["row_id"])
        for r in oof_rows
    }
    if len(seen_oof_keys) != len(oof_rows):
        raise AssertionError("Duplicate OOF prediction records detected")

    # Rank models per (dataset, protocol) and select provisional candidates on group_cv
    summary_index = {
        (r["dataset_id"], r["protocol_id"], r["model_id"]): r for r in model_summary_rows
    }
    candidates: dict[str, Any] = {}
    for dataset_id in datasets:
        for protocol_id in ("group_cv", "conventional_cv"):
            subset = [
                r
                for r in model_summary_rows
                if r["dataset_id"] == dataset_id and r["protocol_id"] == protocol_id
            ]
            subset.sort(key=_selection_sort_key)
            for rank_idx, row in enumerate(subset, start=1):
                row["rank_by_mean_ap"] = rank_idx

        gcv_ranked = sorted(
            [
                r
                for r in model_summary_rows
                if r["dataset_id"] == dataset_id and r["protocol_id"] == "group_cv"
            ],
            key=_selection_sort_key,
        )
        winner = gcv_ranked[0]
        candidates[dataset_id] = {
            "provisional_candidate_model_id": winner["model_id"],
            "display_name": winner["display_name"],
            "selection_criterion": "development group_cv mean_ap -> mean_f1 -> mean_recall -> MODEL_TIE_ORDER",
            "mean_average_precision": winner["average_precision_mean"],
            "std_average_precision": winner["average_precision_std"],
            "mean_f1": winner["f1_mean"],
            "fixed_phase07_model_id": "M5_RandomForest",
            "holdout_status": "LOCKED_UNTIL_PHASE_11",
        }
        error_analysis_by_dataset[dataset_id] = _compute_error_analysis(
            oof_rows,
            group_by_row_all,
            dataset_id,
            str(winner["model_id"]),
        )

    # RQ5 Protocol Comparison (Conventional - Group-aware)
    protocol_comp_rows: list[dict[str, Any]] = []
    for dataset_id in datasets:
        for spec in models:
            g_row = summary_index[(dataset_id, "group_cv", spec.model_id)]
            c_row = summary_index[(dataset_id, "conventional_cv", spec.model_id)]
            comp: dict[str, Any] = {
                "dataset_id": dataset_id,
                "model_id": spec.model_id,
                "display_name": spec.display_name,
            }
            for metric in (
                "average_precision",
                "roc_auc",
                "f1",
                "precision",
                "recall",
                "balanced_accuracy",
                "mcc",
            ):
                gv = g_row.get(f"{metric}_mean")
                cv = c_row.get(f"{metric}_mean")
                comp[f"group_{metric}_mean"] = gv
                comp[f"conv_{metric}_mean"] = cv
                if gv is not None and cv is not None:
                    diff = round(float(cv) - float(gv), 6)
                    comp[f"delta_{metric}"] = diff
                    comp[f"delta_{metric}_pp"] = round(diff * 100.0, 4)
                else:
                    comp[f"delta_{metric}"] = None
                    comp[f"delta_{metric}_pp"] = None
            protocol_comp_rows.append(comp)

    artifacts: dict[str, Any] = {}
    artifacts["fold_metrics.csv"] = _write_csv(
        run_dir / "fold_metrics.csv",
        fold_metric_rows,
        list(fold_metric_rows[0].keys()),
    )
    artifacts["model_summary.csv"] = _write_csv(
        run_dir / "model_summary.csv",
        model_summary_rows,
        list(model_summary_rows[0].keys()),
    )
    artifacts["oof_predictions.csv"] = _write_csv(
        run_dir / "oof_predictions.csv",
        oof_rows,
        list(oof_rows[0].keys()),
    )
    artifacts["confusion_matrices.csv"] = _write_csv(
        run_dir / "confusion_matrices.csv",
        confusion_rows,
        list(confusion_rows[0].keys()),
    )
    artifacts["protocol_comparison.csv"] = _write_csv(
        run_dir / "protocol_comparison.csv",
        protocol_comp_rows,
        list(protocol_comp_rows[0].keys()),
    )
    artifacts["leakage_subgroups.csv"] = _write_csv(
        run_dir / "leakage_subgroups.csv",
        leakage_subgroup_rows,
        list(leakage_subgroup_rows[0].keys()),
    )
    artifacts["timing_summary.csv"] = _write_csv(
        run_dir / "timing_summary.csv",
        timing_rows,
        list(timing_rows[0].keys()),
    )

    curves_path = run_dir / "curves.json"
    curves_path.write_text(json.dumps(curve_data, indent=2) + "\n", encoding="utf-8")
    artifacts["curves.json"] = compute_sha256(curves_path.read_bytes())

    err_path = run_dir / "error_analysis.json"
    err_path.write_text(json.dumps(error_analysis_by_dataset, indent=2) + "\n", encoding="utf-8")
    artifacts["error_analysis.json"] = compute_sha256(err_path.read_bytes())

    cand_path = run_dir / "candidate_selection.json"
    cand_path.write_text(json.dumps(candidates, indent=2) + "\n", encoding="utf-8")
    artifacts["candidate_selection.json"] = compute_sha256(cand_path.read_bytes())

    manifest = {
        "schema_version": "research-experiment-v1.0",
        "run_id": run_id,
        "status": "completed",
        "partition_scope": "development_only",
        "holdout_status": "LOCKED_UNTIL_PHASE_11",
        "created_at": datetime.now(UTC).isoformat(),
        "code_revision": _git_revision(resolved_paths.root.parent),
        "seed": int(protocol["seed"]),
        "protocol_version": protocol["protocol_version"],
        "protocol_sha256": proto_sha,
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "datasets": dataset_manifests,
        "model_configs": model_snapshots,
        "counts": {
            "total_fits": len(fold_metric_rows),
            "total_oof_predictions": len(oof_rows),
        },
        "provisional_candidates": candidates,
        "artifacts": artifacts,
    }
    manifest_path = run_dir / "experiment_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def compare_deterministic_runs(run_dir_a: Path, run_dir_b: Path) -> dict[str, Any]:
    """Verify two experiment runs agree on all deterministic outputs (excluding timings)."""
    oof_a = pd.read_csv(run_dir_a / "oof_predictions.csv")
    oof_b = pd.read_csv(run_dir_b / "oof_predictions.csv")
    if len(oof_a) != len(oof_b):
        raise AssertionError(f"OOF count mismatch: {len(oof_a)} != {len(oof_b)}")

    sort_cols = ["dataset_id", "protocol_id", "model_id", "row_id"]
    oof_a = oof_a.sort_values(sort_cols).reset_index(drop=True)
    oof_b = oof_b.sort_values(sort_cols).reset_index(drop=True)

    if not (oof_a["true_target"] == oof_b["true_target"]).all():
        raise AssertionError("OOF true_target mismatch")
    if not (oof_a["pred_target"] == oof_b["pred_target"]).all():
        raise AssertionError("OOF pred_target mismatch")
    max_score_diff = float(np.max(np.abs(oof_a["positive_score"] - oof_b["positive_score"])))
    if max_score_diff > 1e-7:
        raise AssertionError(f"OOF positive_score diff exceeded tolerance: {max_score_diff}")

    sum_a = pd.read_csv(run_dir_a / "model_summary.csv").sort_values(
        ["dataset_id", "protocol_id", "model_id"]
    ).reset_index(drop=True)
    sum_b = pd.read_csv(run_dir_b / "model_summary.csv").sort_values(
        ["dataset_id", "protocol_id", "model_id"]
    ).reset_index(drop=True)

    max_ap_diff = 0.0
    for col in METRIC_KEYS:
        mcol = f"{col}_mean"
        diff = float(np.max(np.abs(sum_a[mcol].fillna(0.0) - sum_b[mcol].fillna(0.0))))
        if col == "average_precision":
            max_ap_diff = diff
        if diff > 1e-6:
            raise AssertionError(f"Summary metric {mcol} diff exceeded tolerance: {diff}")

    return {
        "oof_rows_compared": len(oof_a),
        "max_score_diff": max_score_diff,
        "max_ap_diff": max_ap_diff,
        "deterministic_match": True,
    }
