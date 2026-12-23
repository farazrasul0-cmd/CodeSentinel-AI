"""Phase 07 review-effort evaluation (20% LOC budget) and TreeSHAP explanations."""

from __future__ import annotations

import json
import math
import platform
import subprocess
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap
import sklearn

from ml_engine.research.data.provenance import ResearchPaths, compute_sha256
from ml_engine.research.experiments import _load_development_inputs, _write_csv
from ml_engine.research.models import MODEL_SPECS, extract_positive_score
from ml_engine.research.preprocessing import (
    build_fold_preprocessor,
    extract_feature_matrix,
)

POLICIES: tuple[str, ...] = (
    "rf_score_per_loc",
    "rf_raw_score",
    "smallest_first",
    "largest_first",
    "random_baseline",
)


def default_effort_config_path(paths: ResearchPaths) -> Path:
    return paths.configs_dir / "effort_v1.json"


def load_effort_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Effort config not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"Invalid effort config JSON in {path}")
    return data


def _git_revision(repo_root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def evaluate_prefix_budget(
    ordered_rows: list[dict[str, Any]],
    budget_loc: float,
    total_positives: int,
) -> dict[str, Any]:
    """Walk an ordered list of modules until the next whole module exceeds budget_loc."""
    spent_loc = 0.0
    reviewed = 0
    found_positives = 0
    for row in ordered_rows:
        loc_val = float(row["loc"])
        if spent_loc + loc_val > budget_loc + 1e-12:
            break
        spent_loc += loc_val
        reviewed += 1
        found_positives += int(row["target"])

    recall = (found_positives / total_positives) if total_positives > 0 else None
    return {
        "modules_reviewed": reviewed,
        "spent_loc": spent_loc,
        "found_defective_modules": found_positives,
        "recall_at_budget": recall,
    }


def rank_policy_rows(
    eligible_rows: list[dict[str, Any]],
    policy: str,
) -> list[dict[str, Any]]:
    """Order eligible modules strictly without reading target labels."""
    if policy == "rf_score_per_loc":
        return sorted(
            eligible_rows,
            key=lambda r: (-(float(r["rf_score"]) / float(r["loc"])), str(r["row_id"])),
        )
    if policy == "rf_raw_score":
        return sorted(
            eligible_rows,
            key=lambda r: (-float(r["rf_score"]), str(r["row_id"])),
        )
    if policy == "smallest_first":
        return sorted(
            eligible_rows,
            key=lambda r: (float(r["loc"]), str(r["row_id"])),
        )
    if policy == "largest_first":
        return sorted(
            eligible_rows,
            key=lambda r: (-float(r["loc"]), str(r["row_id"])),
        )
    raise ValueError(f"Unsupported deterministic policy: {policy}")


def evaluate_prefix_curve_on_grid(
    ordered_rows: list[dict[str, Any]],
    total_loc: float,
    total_positives: int,
    budget_fractions: np.ndarray,
) -> list[float | None]:
    """Evaluate exact whole-module prefix recall at every budget fraction in ascending order."""
    if total_positives <= 0:
        return [None for _ in budget_fractions]
    recalls: list[float | None] = []
    spent_loc = 0.0
    found_positives = 0
    idx = 0
    n_rows = len(ordered_rows)
    for frac in budget_fractions:
        budget_loc = float(frac) * total_loc
        while idx < n_rows:
            loc_val = float(ordered_rows[idx]["loc"])
            if spent_loc + loc_val > budget_loc + 1e-12:
                break
            spent_loc += loc_val
            found_positives += int(ordered_rows[idx]["target"])
            idx += 1
        recalls.append(found_positives / total_positives)
    return recalls


def evaluate_random_permutations_on_grid(
    locs_arr: np.ndarray,
    tgts_arr: np.ndarray,
    total_loc: float,
    total_positives: int,
    budget_fractions: np.ndarray,
    n_perms: int,
    seed: int,
    focus_idx: int = 20,
) -> dict[str, Any]:
    """Evaluate n_perms seeded random orderings across all budget fractions."""
    rng = np.random.default_rng(seed)
    n_elig = len(locs_arr)
    n_grid = len(budget_fractions)
    budgets = budget_fractions * total_loc + 1e-12

    perm_found_sum = np.zeros(n_grid, dtype=np.int64)
    perm_min_found = np.full(n_grid, n_elig + 1, dtype=np.int64)
    perm_max_found = np.zeros(n_grid, dtype=np.int64)
    focus_reviewed: list[int] = []
    focus_spent: list[float] = []
    focus_found: list[int] = []

    for _ in range(n_perms):
        perm = rng.permutation(n_elig)
        cum_loc = np.cumsum(locs_arr[perm])
        cum_pos = np.cumsum(tgts_arr[perm])
        k_rev_vec = np.searchsorted(cum_loc, budgets, side="right")
        found_vec = np.where(k_rev_vec > 0, cum_pos[np.maximum(k_rev_vec - 1, 0)], 0)

        perm_found_sum += found_vec
        perm_min_found = np.minimum(perm_min_found, found_vec)
        perm_max_found = np.maximum(perm_max_found, found_vec)

        k_f = int(k_rev_vec[focus_idx])
        focus_reviewed.append(k_f)
        focus_spent.append(float(cum_loc[k_f - 1]) if k_f > 0 else 0.0)
        focus_found.append(int(found_vec[focus_idx]))

    if total_positives > 0:
        mean_curve = perm_found_sum.astype(np.float64) / (n_perms * total_positives)
        min_curve = perm_min_found.astype(np.float64) / total_positives
        max_curve = perm_max_found.astype(np.float64) / total_positives
    else:
        mean_curve = np.full(n_grid, np.nan, dtype=np.float64)
        min_curve = np.full(n_grid, np.nan, dtype=np.float64)
        max_curve = np.full(n_grid, np.nan, dtype=np.float64)

    return {
        "perm_found_sum": perm_found_sum,
        "perm_min_found": perm_min_found,
        "perm_max_found": perm_max_found,
        "mean_curve": mean_curve,
        "min_curve": min_curve,
        "max_curve": max_curve,
        "focus_reviewed": focus_reviewed,
        "focus_spent": focus_spent,
        "focus_found": focus_found,
    }


def compute_cumulative_curve(
    ordered_rows: list[dict[str, Any]],
    total_loc: float,
    total_positives: int,
) -> list[dict[str, Any]]:
    """Compute step-by-step cumulative LOC fraction vs. defective-module recall."""
    points: list[dict[str, Any]] = [
        {"step": 0, "cum_loc": 0.0, "cum_loc_frac": 0.0, "cum_defective": 0, "recall": 0.0 if total_positives > 0 else None}
    ]
    cum_loc = 0.0
    cum_pos = 0
    for step, row in enumerate(ordered_rows, start=1):
        cum_loc += float(row["loc"])
        cum_pos += int(row["target"])
        points.append(
            {
                "step": step,
                "cum_loc": cum_loc,
                "cum_loc_frac": (cum_loc / total_loc) if total_loc > 0 else 0.0,
                "cum_defective": cum_pos,
                "recall": (cum_pos / total_positives) if total_positives > 0 else None,
            }
        )
    return points


def _extract_positive_shap(
    explainer: shap.TreeExplainer,
    x_val_t: np.ndarray,
    classes: list[int],
) -> tuple[float, np.ndarray]:
    """Extract class-1 base value and (n_samples, n_features) SHAP matrix."""
    pos_idx = classes.index(1)
    raw_sv = explainer.shap_values(x_val_t)
    if isinstance(raw_sv, list):
        sv = np.asarray(raw_sv[pos_idx], dtype=np.float64)
    else:
        arr = np.asarray(raw_sv, dtype=np.float64)
        sv = arr[:, :, pos_idx] if arr.ndim == 3 else arr

    ev = explainer.expected_value
    if isinstance(ev, list | np.ndarray):
        ev_arr = np.asarray(ev, dtype=np.float64).ravel()
        base_val = float(ev_arr[pos_idx]) if len(ev_arr) > 1 else float(ev_arr[0])
    else:
        base_val = float(ev)
    return base_val, sv


def run_effort_and_shap_experiment(
    datasets: list[str],
    run_id: str,
    paths: ResearchPaths | None = None,
    config_path: Path | None = None,
    oof_run_id: str | None = None,
    verify_upstream_md5: bool = True,
    random_permutations: int | None = None,
    reuse_shap_run_id: str | None = None,
) -> dict[str, Any]:
    """Execute Phase 07 review-effort evaluation and TreeSHAP validation explanations."""
    resolved_paths = paths or ResearchPaths.default()
    resolved_cfg_path = config_path or default_effort_config_path(resolved_paths)
    cfg = load_effort_config(resolved_cfg_path)
    cfg_sha = compute_sha256(resolved_cfg_path.read_bytes())

    run_dir = resolved_paths.runs_dir / run_id
    if run_dir.exists():
        raise FileExistsError(f"Run directory '{run_dir}' already exists.")
    run_dir.mkdir(parents=True, exist_ok=False)

    src_oof_id = oof_run_id or str(cfg["source_oof_run_id"])
    oof_path = resolved_paths.runs_dir / src_oof_id / "oof_predictions.csv"
    if not oof_path.exists():
        raise FileNotFoundError(f"Saved OOF predictions not found: {oof_path}")
    oof_df = pd.read_csv(oof_path, float_precision="round_trip")
    oof_rf = oof_df[
        (oof_df["protocol_id"] == "group_cv")
        & (oof_df["model_id"] == str(cfg["model_id"]))
    ]

    budget_frac = float(cfg["budget_fraction"])
    n_perms = random_permutations if random_permutations is not None else int(cfg["random_permutations"])
    base_seed = int(cfg["random_seed"])
    score_tol = float(cfg["shap"]["score_reproduction_tolerance"])
    add_tol = float(cfg["shap"]["additivity_tolerance"])

    rf_spec = next(m for m in MODEL_SPECS if m.model_id == str(cfg["model_id"]))

    effort_fold_rows: list[dict[str, Any]] = []
    effort_summary_rows: list[dict[str, Any]] = []
    curve_rows: list[dict[str, Any]] = []
    random_curve_detail_rows: list[dict[str, Any]] = []
    shap_fold_rows: list[dict[str, Any]] = []
    shap_global_rows: list[dict[str, Any]] = []
    local_examples: dict[str, Any] = {}
    exclusions_log: list[dict[str, Any]] = []
    dataset_manifests: dict[str, Any] = {}
    max_score_repro_diff = 0.0
    max_shap_additivity_diff = 0.0
    reused_shap_checksums: dict[str, str] = {}

    if reuse_shap_run_id is not None:
        src_shap_dir = resolved_paths.runs_dir / reuse_shap_run_id
        src_manifest_path = src_shap_dir / "effort_manifest.json"
        if not src_manifest_path.exists():
            raise FileNotFoundError(f"Source SHAP run manifest missing: {src_manifest_path}")
        src_manifest = json.loads(src_manifest_path.read_text(encoding="utf-8"))
        for fname in ("shap_fold_importance.csv", "shap_global_importance.csv", "shap_local_examples.json"):
            src_f = src_shap_dir / fname
            actual_sha = compute_sha256(src_f.read_bytes())
            expected_sha = src_manifest["artifacts"][fname]
            if actual_sha != expected_sha:
                raise AssertionError(f"SHAP source artifact checksum mismatch for {fname}: {actual_sha} != {expected_sha}")
            reused_shap_checksums[fname] = actual_sha
        max_score_repro_diff = float(src_manifest["verification"]["max_score_reproduction_diff"])
        max_shap_additivity_diff = float(src_manifest["verification"]["max_shap_additivity_diff"])

    for dataset_id in datasets:
        part_manifest, dev_rows, group_by_row, folds_by_protocol = _load_development_inputs(
            dataset_id,
            resolved_paths,
            verify_upstream_md5=verify_upstream_md5,
        )
        dataset_manifests[dataset_id] = {
            "dataset_sha256": part_manifest["dataset_sha256"],
            "dev_observations": len(dev_rows),
        }
        all_feat_names = list(part_manifest["feature_allowlist"])
        loc_idx = all_feat_names.index(str(cfg["loc_field"]))
        gcv_map = folds_by_protocol["group_cv"]
        unique_folds = sorted(set(gcv_map.values()))

        ds_oof = oof_rf[oof_rf["dataset_id"] == dataset_id]
        oof_score_map = dict(zip(ds_oof["row_id"], ds_oof["positive_score"], strict=True))
        oof_pred_map = dict(zip(ds_oof["row_id"], ds_oof["pred_target"], strict=True))

        x_all = extract_feature_matrix(dev_rows, len(all_feat_names))
        y_all = np.asarray([r.target for r in dev_rows], dtype=np.int64)
        row_ids = [r.row_id for r in dev_rows]
        fold_arr = np.asarray([gcv_map[rid] for rid in row_ids], dtype=np.int64)

        ds_policy_recalls: dict[str, list[float]] = defaultdict(list)
        ds_policy_totals: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        ds_shap_fold_means: dict[str, list[float]] = defaultdict(list)
        ds_val_records: list[dict[str, Any]] = []

        # Collect pooled curve interpolation grid (0%..100% in 1% increments)
        grid = np.linspace(0.0, 1.0, 101)
        ds_curve_interp: dict[str, list[np.ndarray]] = defaultdict(list)

        for fold_idx in unique_folds:
            val_mask = fold_arr == fold_idx
            train_mask = ~val_mask
            x_train, y_train = x_all[train_mask], y_all[train_mask]
            x_val, y_val = x_all[val_mask], y_all[val_mask]
            val_indices = np.where(val_mask)[0]

            if reuse_shap_run_id is None:
                # Refit fixed M5_RandomForest with identical preprocessing and verify exact score parity
                prep = build_fold_preprocessor(rf_spec.requires_scaling)
                rf_est = rf_spec.factory()
                x_train_t = prep.fit_transform(x_train, y_train)
                rf_est.fit(x_train_t, y_train)
                x_val_t = prep.transform(x_val)
                refit_scores = extract_positive_score(rf_est, x_val_t, rf_spec.score_type)
                retained_mask = prep.named_steps["variance_filter"].get_support()
                active_features = [f for f, keep in zip(all_feat_names, retained_mask, strict=True) if keep]

                saved_scores = np.asarray([oof_score_map[row_ids[i]] for i in val_indices], dtype=np.float64)
                fold_repro_diff = float(np.max(np.abs(refit_scores - saved_scores)))
                max_score_repro_diff = max(max_score_repro_diff, fold_repro_diff)
                if fold_repro_diff > score_tol:
                    raise AssertionError(
                        f"Refit RF score mismatch in {dataset_id} fold {fold_idx}: {fold_repro_diff} > {score_tol}"
                    )

                # TreeSHAP on validation rows only
                explainer = shap.TreeExplainer(rf_est)
                base_val, sv = _extract_positive_shap(explainer, x_val_t, list(rf_est.classes_))
                if sv.shape != x_val_t.shape:
                    raise AssertionError(f"SHAP shape mismatch: {sv.shape} != {x_val_t.shape}")
                reconstructed = base_val + np.sum(sv, axis=1)
                add_diff = float(np.max(np.abs(reconstructed - refit_scores)))
                max_shap_additivity_diff = max(max_shap_additivity_diff, add_diff)
                if add_diff > add_tol:
                    raise AssertionError(
                        f"SHAP additivity failed in {dataset_id} fold {fold_idx}: {add_diff} > {add_tol}"
                    )

                mean_abs_sv = np.mean(np.abs(sv), axis=0)
                for f_i, fname in enumerate(active_features):
                    val_imp = float(mean_abs_sv[f_i])
                    ds_shap_fold_means[fname].append(val_imp)
                    shap_fold_rows.append(
                        {
                            "dataset_id": dataset_id,
                            "fold": fold_idx,
                            "feature_name": fname,
                            "mean_abs_shap": round(val_imp, 8),
                        }
                    )

                for local_i, global_i in enumerate(val_indices):
                    rid = row_ids[global_i]
                    top_f_idx = int(np.argmax(np.abs(sv[local_i])))
                    ds_val_records.append(
                        {
                            "row_id": rid,
                            "group_id": group_by_row[rid],
                            "fold": fold_idx,
                            "true_target": int(y_val[local_i]),
                            "pred_target": int(oof_pred_map[rid]),
                            "rf_score": float(saved_scores[local_i]),
                            "loc": dev_rows[global_i].features[loc_idx],
                            "base_value": base_val,
                            "shap_sum": float(np.sum(sv[local_i])),
                            "top_feature": active_features[top_f_idx],
                            "top_feature_shap": float(sv[local_i, top_f_idx]),
                            "shap_vector": {
                                fn: round(float(sv[local_i, j]), 6)
                                for j, fn in enumerate(active_features)
                            },
                        }
                    )

            # Build eligible rows for 20% LOC review effort
            eligible_rows: list[dict[str, Any]] = []
            for global_i in val_indices:
                rid = row_ids[global_i]
                loc_v = dev_rows[global_i].features[loc_idx]
                if loc_v is None or not math.isfinite(loc_v) or loc_v <= 0.0:
                    exclusions_log.append(
                        {"dataset_id": dataset_id, "fold": fold_idx, "row_id": rid, "loc": loc_v, "reason": "nonpositive_or_missing_loc"}
                    )
                    continue
                eligible_rows.append(
                    {
                        "row_id": rid,
                        "loc": float(loc_v),
                        "target": int(dev_rows[global_i].target),
                        "rf_score": float(oof_score_map[rid]),
                    }
                )

            total_loc = sum(r["loc"] for r in eligible_rows)
            total_pos = sum(r["target"] for r in eligible_rows)
            budget_loc = budget_frac * total_loc

            for policy in ("rf_score_per_loc", "rf_raw_score", "smallest_first", "largest_first"):
                ordered = rank_policy_rows(eligible_rows, policy)
                res = evaluate_prefix_budget(ordered, budget_loc, total_pos)
                effort_fold_rows.append(
                    {
                        "dataset_id": dataset_id,
                        "fold": fold_idx,
                        "policy": policy,
                        "eligible_modules": len(eligible_rows),
                        "eligible_loc": total_loc,
                        "budget_loc": round(budget_loc, 4),
                        "eligible_defective_modules": total_pos,
                        "modules_reviewed": res["modules_reviewed"],
                        "spent_loc": res["spent_loc"],
                        "spent_loc_pct": round((res["spent_loc"] / total_loc) * 100.0, 4) if total_loc > 0 else 0.0,
                        "found_defective_modules": res["found_defective_modules"],
                        "recall_at_20pct_loc": round(res["recall_at_budget"], 6) if res["recall_at_budget"] is not None else None,
                    }
                )
                if res["recall_at_budget"] is not None:
                    ds_policy_recalls[policy].append(float(res["recall_at_budget"]))
                ds_policy_totals[policy]["eligible_modules"] += len(eligible_rows)
                ds_policy_totals[policy]["eligible_loc"] += total_loc
                ds_policy_totals[policy]["eligible_defective"] += total_pos
                ds_policy_totals[policy]["modules_reviewed"] += res["modules_reviewed"]
                ds_policy_totals[policy]["spent_loc"] += res["spent_loc"]
                ds_policy_totals[policy]["found_defective"] += res["found_defective_modules"]

                curve_vals = evaluate_prefix_curve_on_grid(ordered, total_loc, total_pos, grid)
                ds_curve_interp[policy].append(
                    np.asarray([np.nan if v is None else v for v in curve_vals], dtype=np.float64)
                )

            # Random baseline (1,000 seeded permutations) across all 101 budgets
            locs_arr = np.asarray([r["loc"] for r in eligible_rows], dtype=np.float64)
            tgts_arr = np.asarray([r["target"] for r in eligible_rows], dtype=np.int64)
            rand_res = evaluate_random_permutations_on_grid(
                locs_arr=locs_arr,
                tgts_arr=tgts_arr,
                total_loc=total_loc,
                total_positives=total_pos,
                budget_fractions=grid,
                n_perms=n_perms,
                seed=base_seed + fold_idx,
                focus_idx=20,
            )
            rand_reviewed = rand_res["focus_reviewed"]
            rand_spent = rand_res["focus_spent"]
            rand_found = rand_res["focus_found"]
            mean_r_rec = float(rand_res["mean_curve"][20]) if total_pos > 0 else None
            print(f"[PHASE07] {dataset_id} fold {fold_idx} complete ({len(eligible_rows)} val rows)", flush=True)

            for g_i, g_val in enumerate(grid):
                random_curve_detail_rows.append(
                    {
                        "dataset_id": dataset_id,
                        "fold": fold_idx,
                        "loc_fraction": round(float(g_val), 2),
                        "n_permutations": n_perms,
                        "eligible_defective_modules": total_pos,
                        "perm_found_sum": int(rand_res["perm_found_sum"][g_i]),
                        "fold_mean_recall": float(rand_res["mean_curve"][g_i]) if total_pos > 0 else None,
                        "empirical_min_recall": float(rand_res["min_curve"][g_i]) if total_pos > 0 else None,
                        "empirical_max_recall": float(rand_res["max_curve"][g_i]) if total_pos > 0 else None,
                    }
                )

            effort_fold_rows.append(
                {
                    "dataset_id": dataset_id,
                    "fold": fold_idx,
                    "policy": "random_baseline",
                    "eligible_modules": len(eligible_rows),
                    "eligible_loc": total_loc,
                    "budget_loc": round(budget_loc, 4),
                    "eligible_defective_modules": total_pos,
                    "modules_reviewed": round(float(np.mean(rand_reviewed)), 2),
                    "spent_loc": round(float(np.mean(rand_spent)), 2),
                    "spent_loc_pct": round((float(np.mean(rand_spent)) / total_loc) * 100.0, 4) if total_loc > 0 else 0.0,
                    "found_defective_modules": round(float(np.mean(rand_found)), 2),
                    "recall_at_20pct_loc": round(mean_r_rec, 6) if mean_r_rec is not None else None,
                }
            )
            if mean_r_rec is not None:
                ds_policy_recalls["random_baseline"].append(mean_r_rec)
            ds_policy_totals["random_baseline"]["eligible_modules"] += len(eligible_rows)
            ds_policy_totals["random_baseline"]["eligible_loc"] += total_loc
            ds_policy_totals["random_baseline"]["eligible_defective"] += total_pos
            ds_policy_totals["random_baseline"]["modules_reviewed"] += float(np.mean(rand_reviewed))
            ds_policy_totals["random_baseline"]["spent_loc"] += float(np.mean(rand_spent))
            ds_policy_totals["random_baseline"]["found_defective"] += float(np.mean(rand_found))
            ds_curve_interp["random_baseline"].append(rand_res["mean_curve"])

        # Summarize policies for dataset
        for policy in POLICIES:
            recs = ds_policy_recalls[policy]
            tots = ds_policy_totals[policy]
            pooled_rec = (
                tots["found_defective"] / tots["eligible_defective"]
                if tots["eligible_defective"] > 0
                else None
            )
            effort_summary_rows.append(
                {
                    "dataset_id": dataset_id,
                    "policy": policy,
                    "fold_recall_mean": round(float(np.mean(recs)), 6) if recs else None,
                    "fold_recall_std": round(float(np.std(recs, ddof=1)), 6) if len(recs) > 1 else 0.0,
                    "pooled_recall_at_20pct_loc": round(float(pooled_rec), 6) if pooled_rec is not None else None,
                    "pooled_modules_reviewed": round(tots["modules_reviewed"], 2),
                    "pooled_eligible_modules": int(tots["eligible_modules"]),
                    "pooled_spent_loc": round(tots["spent_loc"], 2),
                    "pooled_eligible_loc": round(tots["eligible_loc"], 2),
                    "pooled_found_defective": round(tots["found_defective"], 2),
                    "pooled_eligible_defective": int(tots["eligible_defective"]),
                }
            )
            interp_stack = np.vstack(ds_curve_interp[policy])
            valid_counts = np.sum(~np.isnan(interp_stack), axis=0)
            mean_curve = np.where(valid_counts > 0, np.nanmean(interp_stack, axis=0), np.nan)
            std_curve = np.where(valid_counts > 1, np.nanstd(interp_stack, axis=0, ddof=1), 0.0)
            for g_i, g_val in enumerate(grid):
                m_val = float(mean_curve[g_i]) if valid_counts[g_i] > 0 else None
                s_val = float(std_curve[g_i]) if valid_counts[g_i] > 0 else None
                curve_rows.append(
                    {
                        "dataset_id": dataset_id,
                        "policy": policy,
                        "loc_fraction": round(float(g_val), 2),
                        "mean_recall": round(m_val, 6) if m_val is not None else None,
                        "std_recall": round(s_val, 6) if s_val is not None else None,
                        "null_reason": "no_positive_modules" if m_val is None else "",
                    }
                )

        if reuse_shap_run_id is None:
            # Global SHAP summary & stability across 10 folds
            for fname, vals in ds_shap_fold_means.items():
                arr = np.asarray(vals, dtype=np.float64)
                shap_global_rows.append(
                    {
                        "dataset_id": dataset_id,
                        "feature_name": fname,
                        "folds_present": len(vals),
                        "mean_abs_shap": round(float(np.mean(arr)), 6),
                        "std_abs_shap": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 6),
                    }
                )

            # Reproducible local examples (TP, FP, FN)
            tps = sorted([r for r in ds_val_records if r["true_target"] == 1 and r["pred_target"] == 1], key=lambda r: (-r["rf_score"], r["row_id"]))
            fps = sorted([r for r in ds_val_records if r["true_target"] == 0 and r["pred_target"] == 1], key=lambda r: (-r["rf_score"], r["row_id"]))
            fns = sorted([r for r in ds_val_records if r["true_target"] == 1 and r["pred_target"] == 0], key=lambda r: (r["rf_score"], r["row_id"]))
            local_examples[dataset_id] = {
                "true_positive": tps[0] if tps else None,
                "false_positive": fps[0] if fps else None,
                "false_negative": fns[0] if fns else None,
            }

    artifacts: dict[str, str] = {}
    artifacts["effort_fold_results.csv"] = _write_csv(
        run_dir / "effort_fold_results.csv", effort_fold_rows, list(effort_fold_rows[0].keys())
    )
    artifacts["effort_summary.csv"] = _write_csv(
        run_dir / "effort_summary.csv", effort_summary_rows, list(effort_summary_rows[0].keys())
    )
    artifacts["recall_vs_loc_curve.csv"] = _write_csv(
        run_dir / "recall_vs_loc_curve.csv", curve_rows, list(curve_rows[0].keys())
    )
    artifacts["random_fold_curve_details.csv"] = _write_csv(
        run_dir / "random_fold_curve_details.csv",
        random_curve_detail_rows,
        list(random_curve_detail_rows[0].keys()),
    )

    if reuse_shap_run_id is None:
        shap_global_df = pd.DataFrame(shap_global_rows).sort_values(
            ["dataset_id", "mean_abs_shap"], ascending=[True, False]
        )
        shap_global_df["rank"] = shap_global_df.groupby("dataset_id").cumcount() + 1
        artifacts["shap_fold_importance.csv"] = _write_csv(
            run_dir / "shap_fold_importance.csv", shap_fold_rows, list(shap_fold_rows[0].keys())
        )
        shap_global_path = run_dir / "shap_global_importance.csv"
        shap_global_df.to_csv(shap_global_path, index=False)
        artifacts["shap_global_importance.csv"] = compute_sha256(shap_global_path.read_bytes())

        loc_path = run_dir / "shap_local_examples.json"
        loc_path.write_text(json.dumps(local_examples, indent=2) + "\n", encoding="utf-8")
        artifacts["shap_local_examples.json"] = compute_sha256(loc_path.read_bytes())
    else:
        src_shap_dir = resolved_paths.runs_dir / reuse_shap_run_id
        for fname in ("shap_fold_importance.csv", "shap_global_importance.csv", "shap_local_examples.json"):
            dst_f = run_dir / fname
            dst_f.write_bytes((src_shap_dir / fname).read_bytes())
            artifacts[fname] = reused_shap_checksums[fname]

    exc_path = run_dir / "exclusions.json"
    exc_path.write_text(json.dumps(exclusions_log, indent=2) + "\n", encoding="utf-8")
    artifacts["exclusions.json"] = compute_sha256(exc_path.read_bytes())

    manifest = {
        "schema_version": "research-effort-shap-v1.0",
        "run_id": run_id,
        "status": "completed",
        "partition_scope": "development_group_cv_only",
        "holdout_status": "LOCKED_UNTIL_PHASE_11",
        "created_at": datetime.now(UTC).isoformat(),
        "code_revision": _git_revision(resolved_paths.root.parent),
        "effort_config_version": cfg["effort_config_version"],
        "effort_config_sha256": cfg_sha,
        "source_oof_run_id": src_oof_id,
        "supersedes_run_id": reuse_shap_run_id,
        "reused_shap_from_run_id": reuse_shap_run_id,
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "shap": shap.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "datasets": dataset_manifests,
        "verification": {
            "max_score_reproduction_diff": max_score_repro_diff,
            "max_shap_additivity_diff": max_shap_additivity_diff,
            "exclusions_count": len(exclusions_log),
        },
        "artifacts": artifacts,
    }
    (run_dir / "effort_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest
