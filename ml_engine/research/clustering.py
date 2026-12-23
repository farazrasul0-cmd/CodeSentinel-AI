"""Phase 08 exploratory clustering engine (K-means and DBSCAN) on development data."""

from __future__ import annotations

import json
import platform
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from ml_engine.research.data.provenance import ResearchPaths, compute_sha256
from ml_engine.research.data.registry import get_dataset_spec
from ml_engine.research.data.validation import ValidatedRow
from ml_engine.research.experiments import (
    _git_revision,
    _load_development_inputs,
    _write_csv,
)
from ml_engine.research.preprocessing import extract_feature_matrix


def default_clustering_config_path(paths: ResearchPaths | None = None) -> Path:
    resolved = paths or ResearchPaths.default()
    return resolved.configs_dir / "clustering_v1.json"


def load_clustering_config(config_path: Path | None = None) -> tuple[dict[str, Any], str]:
    path = config_path or default_clustering_config_path()
    raw = path.read_bytes()
    return json.loads(raw.decode("utf-8")), compute_sha256(raw)


def fit_label_free_preprocessor(
    rows: list[ValidatedRow],
    feature_names: tuple[str, ...],
    apply_log1p_nonnegative: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit label-free preprocessing on a project's development feature matrix only.

    Steps:
      1. Extract native 21-feature matrix (no defects, row_id, group_id, folds, etc.).
      2. Median-impute missing cells.
      3. Remove constant (zero-variance) features.
      4. Apply log1p to verified nonnegative retained features.
      5. Standardize with StandardScaler.
    """
    n_features = len(feature_names)
    X_raw = extract_feature_matrix(rows, n_features)
    missing_counts = {
        name: int(np.isnan(X_raw[:, idx]).sum()) for idx, name in enumerate(feature_names)
    }

    imputer = SimpleImputer(strategy="median")
    X_imp = imputer.fit_transform(X_raw)
    medians = {
        name: float(imputer.statistics_[idx]) for idx, name in enumerate(feature_names)
    }

    vt = VarianceThreshold(threshold=0.0)
    X_var = vt.fit_transform(X_imp)
    support = vt.get_support()
    retained_features = [name for name, keep in zip(feature_names, support, strict=True) if keep]
    removed_constant_features = [
        name for name, keep in zip(feature_names, support, strict=True) if not keep
    ]

    log1p_applied_features: list[str] = []
    log1p_skipped_negative_features: list[str] = []
    X_trans = X_var.copy()
    if apply_log1p_nonnegative and X_trans.shape[1] > 0:
        for col_idx, feat_name in enumerate(retained_features):
            if float(np.min(X_trans[:, col_idx])) >= 0.0:
                X_trans[:, col_idx] = np.log1p(X_trans[:, col_idx])
                log1p_applied_features.append(feat_name)
            else:
                log1p_skipped_negative_features.append(feat_name)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_trans) if X_trans.shape[1] > 0 else X_trans
    scaler_means = (
        {
            feat: float(mean_val)
            for feat, mean_val in zip(retained_features, scaler.mean_, strict=True)
        }
        if X_trans.shape[1] > 0
        else {}
    )
    scaler_scales = (
        {
            feat: float(scale_val)
            for feat, scale_val in zip(retained_features, scaler.scale_, strict=True)
        }
        if X_trans.shape[1] > 0
        else {}
    )

    summary = {
        "n_rows": int(X_raw.shape[0]),
        "input_feature_count": n_features,
        "input_feature_order": list(feature_names),
        "missing_counts": missing_counts,
        "total_missing_cells": int(sum(missing_counts.values())),
        "imputation_medians": medians,
        "retained_feature_count": len(retained_features),
        "retained_features": retained_features,
        "removed_constant_features": removed_constant_features,
        "log1p_applied_features": log1p_applied_features,
        "log1p_skipped_negative_features": log1p_skipped_negative_features,
        "scaler_means": scaler_means,
        "scaler_scales": scaler_scales,
        "transformed_matrix_sha256": compute_sha256(np.ascontiguousarray(X_scaled).tobytes()),
    }
    return X_scaled, summary


def compute_safe_silhouette(
    X: np.ndarray,
    labels: np.ndarray,
) -> tuple[float | None, str | None]:
    """Compute Euclidean silhouette only when 2 <= n_clusters < n_rows."""
    n_rows = int(X.shape[0])
    unique_labels = np.unique(labels)
    n_clusters = len(unique_labels)
    if n_clusters < 2:
        return None, "fewer_than_2_clusters"
    if n_clusters >= n_rows:
        return None, "n_clusters_equals_or_exceeds_n_rows"
    return float(silhouette_score(X, labels, metric="euclidean")), None


def run_kmeans_sweep(
    X_scaled: np.ndarray,
    k_values: list[int],
    seeds: list[int],
    n_init: int = 10,
    max_iter: int = 300,
) -> dict[str, Any]:
    """Run K-means across k_values and seeds, computing silhouette and pairwise ARI."""
    n_rows = int(X_scaled.shape[0])
    per_fit_records: list[dict[str, Any]] = []
    per_k_records: list[dict[str, Any]] = []
    labels_by_k_seed: dict[tuple[int, int], np.ndarray] = {}

    for k in k_values:
        seed_labels: dict[int, np.ndarray] = {}
        seed_fits: list[dict[str, Any]] = []
        for seed in seeds:
            km = KMeans(
                n_clusters=k,
                init="k-means++",
                n_init=n_init,
                max_iter=max_iter,
                random_state=seed,
            )
            labels = km.fit_predict(X_scaled)
            seed_labels[seed] = labels
            labels_by_k_seed[(k, seed)] = labels

            counts = Counter(int(x) for x in labels)
            n_unique = len(counts)
            smallest_count = min(counts.values()) if counts else 0
            smallest_frac = float(smallest_count / n_rows) if n_rows > 0 else 0.0
            sil, sil_reason = compute_safe_silhouette(X_scaled, labels)
            collapsed = n_unique < k

            fit_rec = {
                "k": int(k),
                "seed": int(seed),
                "inertia": float(km.inertia_),
                "n_unique_clusters": int(n_unique),
                "collapsed": bool(collapsed),
                "smallest_cluster_count": int(smallest_count),
                "smallest_cluster_fraction": smallest_frac,
                "cluster_sizes_json": json.dumps(
                    {str(cid): int(cnt) for cid, cnt in sorted(counts.items())}
                ),
                "silhouette": sil,
                "silhouette_null_reason": sil_reason or "",
            }
            seed_fits.append(fit_rec)
            per_fit_records.append(fit_rec)

        pairwise_aris: list[float] = []
        per_seed_mean_ari: dict[int, float] = {}
        for i, s1 in enumerate(seeds):
            others: list[float] = []
            for j, s2 in enumerate(seeds):
                if i == j:
                    continue
                ari = float(adjusted_rand_score(seed_labels[s1], seed_labels[s2]))
                others.append(ari)
                if i < j:
                    pairwise_aris.append(ari)
            per_seed_mean_ari[s1] = float(np.mean(others)) if others else 1.0

        for fit_rec in seed_fits:
            seed_val = cast(int, fit_rec["seed"])
            fit_rec["mean_ari_with_other_seeds"] = per_seed_mean_ari[seed_val]

        valid_sils = [f["silhouette"] for f in seed_fits if f["silhouette"] is not None]
        all_valid = len(valid_sils) == len(seeds) and not any(f["collapsed"] for f in seed_fits)
        per_k_records.append(
            {
                "k": int(k),
                "all_seeds_valid": bool(all_valid),
                "valid_silhouette_count": len(valid_sils),
                "collapsed_seed_count": sum(1 for f in seed_fits if f["collapsed"]),
                "mean_silhouette": float(np.mean(valid_sils)) if valid_sils else None,
                "std_silhouette": float(np.std(valid_sils, ddof=1)) if len(valid_sils) > 1 else 0.0,
                "mean_pairwise_ari": float(np.mean(pairwise_aris)) if pairwise_aris else 1.0,
                "min_pairwise_ari": float(np.min(pairwise_aris)) if pairwise_aris else 1.0,
                "max_pairwise_ari": float(np.max(pairwise_aris)) if pairwise_aris else 1.0,
                "mean_inertia": float(np.mean([f["inertia"] for f in seed_fits])),
                "min_smallest_cluster_fraction": float(
                    min(f["smallest_cluster_fraction"] for f in seed_fits)
                ),
            }
        )

    valid_k_candidates = [
        rec for rec in per_k_records if rec["all_seeds_valid"] and rec["mean_silhouette"] is not None
    ]
    if not valid_k_candidates:
        valid_k_candidates = [rec for rec in per_k_records if rec["mean_silhouette"] is not None]

    selected_k_rec: dict[str, Any] | None = None
    selected_seed: int | None = None
    selected_labels: np.ndarray | None = None
    selection_reason = "no_valid_kmeans_solution"

    if valid_k_candidates:
        valid_k_candidates.sort(
            key=lambda r: (
                -float(r["mean_silhouette"]),
                -float(r["mean_pairwise_ari"]),
                int(r["k"]),
            )
        )
        selected_k_rec = valid_k_candidates[0]
        sel_k = int(selected_k_rec["k"])
        k_fits = [f for f in per_fit_records if f["k"] == sel_k]
        k_fits.sort(
            key=lambda f: (
                -float(f["mean_ari_with_other_seeds"]),
                int(f["seed"]),
            )
        )
        selected_seed = int(k_fits[0]["seed"])
        selected_labels = labels_by_k_seed[(sel_k, selected_seed)]
        selection_reason = (
            f"highest_mean_silhouette_k={sel_k}_seed={selected_seed}"
        )

    return {
        "per_fit_records": per_fit_records,
        "per_k_records": per_k_records,
        "selected_k": int(selected_k_rec["k"]) if selected_k_rec else None,
        "selected_seed": selected_seed,
        "selected_k_summary": selected_k_rec,
        "selected_labels": selected_labels,
        "selection_reason": selection_reason,
    }


def compute_k_distance_candidates(
    X_scaled: np.ndarray,
    min_samples_grid: list[int],
    percentiles: list[int],
    quantile_method: str = "linear",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute sorted k-NN distances (counting point itself) and candidate eps values."""
    kdist_rows: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    omitted_candidates: list[dict[str, Any]] = []
    n_rows = int(X_scaled.shape[0])

    for ms in min_samples_grid:
        eff_neighbors = min(ms, n_rows)
        nn = NearestNeighbors(n_neighbors=eff_neighbors, metric="euclidean")
        nn.fit(X_scaled)
        dists, _ = nn.kneighbors(X_scaled)
        k_dists = np.sort(dists[:, -1])
        for rank_idx, val in enumerate(k_dists):
            kdist_rows.append(
                {
                    "min_samples": int(ms),
                    "sorted_index": int(rank_idx),
                    "k_distance": float(val),
                }
            )

        seen_eps: set[float] = set()
        for pct in percentiles:
            eps_val = float(np.percentile(k_dists, pct, method=cast(Any, quantile_method)))
            if eps_val <= 0.0:
                omitted_candidates.append(
                    {
                        "min_samples": int(ms),
                        "percentile": int(pct),
                        "eps": eps_val,
                        "reason": "nonpositive_eps_from_duplicate_neighborhood",
                    }
                )
                continue
            if eps_val in seen_eps:
                omitted_candidates.append(
                    {
                        "min_samples": int(ms),
                        "percentile": int(pct),
                        "eps": eps_val,
                        "reason": "duplicate_eps_within_min_samples",
                    }
                )
                continue
            seen_eps.add(eps_val)
            candidates.append(
                {
                    "min_samples": int(ms),
                    "percentile": int(pct),
                    "eps": eps_val,
                }
            )

    return kdist_rows, candidates, omitted_candidates


def run_dbscan_sweep(
    X_scaled: np.ndarray,
    min_samples_grid: list[int],
    percentiles: list[int],
    quantile_method: str = "linear",
    min_non_noise_coverage: float = 0.80,
) -> dict[str, Any]:
    """Run DBSCAN over k-distance percentile eps candidates and evaluate non-noise quality."""
    n_rows = int(X_scaled.shape[0])
    kdist_rows, candidates, omitted = compute_k_distance_candidates(
        X_scaled,
        min_samples_grid=min_samples_grid,
        percentiles=percentiles,
        quantile_method=quantile_method,
    )

    grid_records: list[dict[str, Any]] = []
    labels_by_key: dict[tuple[int, int], np.ndarray] = {}

    for cand in candidates:
        ms = int(cand["min_samples"])
        pct = int(cand["percentile"])
        eps_val = float(cand["eps"])
        db = DBSCAN(eps=eps_val, min_samples=ms, metric="euclidean")
        labels = db.fit_predict(X_scaled)
        labels_by_key[(ms, pct)] = labels

        noise_mask = labels == -1
        noise_count = int(np.sum(noise_mask))
        non_noise_mask = ~noise_mask
        non_noise_count = int(n_rows - noise_count)
        non_noise_coverage = float(non_noise_count / n_rows) if n_rows > 0 else 0.0
        noise_fraction = float(noise_count / n_rows) if n_rows > 0 else 0.0

        cluster_counts = Counter(int(x) for x in labels[non_noise_mask])
        n_clusters = len(cluster_counts)
        largest_cluster = max(cluster_counts.values()) if cluster_counts else 0
        smallest_cluster = min(cluster_counts.values()) if cluster_counts else 0

        if non_noise_count == 0:
            sil: float | None = None
            sil_reason: str | None = "all_noise"
        elif n_clusters < 2:
            sil = None
            sil_reason = "fewer_than_2_non_noise_clusters"
        elif n_clusters >= non_noise_count:
            sil = None
            sil_reason = "n_clusters_equals_or_exceeds_non_noise_rows"
        else:
            sil = float(silhouette_score(X_scaled[non_noise_mask], labels[non_noise_mask], metric="euclidean"))
            sil_reason = None

        grid_records.append(
            {
                "min_samples": ms,
                "eps_percentile": pct,
                "eps": eps_val,
                "n_clusters_excl_noise": int(n_clusters),
                "noise_count": noise_count,
                "noise_fraction": noise_fraction,
                "non_noise_count": non_noise_count,
                "non_noise_coverage": non_noise_coverage,
                "largest_cluster_count": int(largest_cluster),
                "smallest_cluster_count": int(smallest_cluster),
                "cluster_sizes_json": json.dumps(
                    {str(cid): int(cnt) for cid, cnt in sorted(cluster_counts.items())}
                ),
                "non_noise_silhouette": sil,
                "silhouette_null_reason": sil_reason or "",
                "meets_coverage_threshold": bool(non_noise_coverage >= min_non_noise_coverage),
            }
        )

    qualifying = [
        r
        for r in grid_records
        if r["non_noise_silhouette"] is not None and r["meets_coverage_threshold"]
    ]
    selected_rec: dict[str, Any] | None = None
    selected_labels: np.ndarray | None = None
    illustrative_rec: dict[str, Any] | None = None
    illustrative_labels: np.ndarray | None = None

    if qualifying:
        qualifying.sort(
            key=lambda r: (
                -float(r["non_noise_silhouette"]),
                -float(r["non_noise_coverage"]),
                int(r["min_samples"]),
                float(r["eps"]),
            )
        )
        selected_rec = qualifying[0]
        selected_labels = labels_by_key[
            (int(selected_rec["min_samples"]), int(selected_rec["eps_percentile"]))
        ]
        selection_reason = (
            f"qualified_coverage>={min_non_noise_coverage:.2f}_"
            f"ms={selected_rec['min_samples']}_p{selected_rec['eps_percentile']}"
        )
    else:
        selection_reason = (
            f"no_candidate_met_min_coverage_{min_non_noise_coverage:.2f}_with_valid_non_noise_silhouette"
        )
        valid_any = [r for r in grid_records if r["non_noise_silhouette"] is not None]
        if valid_any:
            valid_any.sort(
                key=lambda r: (
                    -float(r["non_noise_silhouette"]),
                    -float(r["non_noise_coverage"]),
                    int(r["min_samples"]),
                    float(r["eps"]),
                )
            )
            illustrative_rec = valid_any[0]
            illustrative_labels = labels_by_key[
                (int(illustrative_rec["min_samples"]), int(illustrative_rec["eps_percentile"]))
            ]

    return {
        "kdist_rows": kdist_rows,
        "omitted_candidates": omitted,
        "grid_records": grid_records,
        "selected_record": selected_rec,
        "selected_labels": selected_labels,
        "illustrative_record": illustrative_rec,
        "illustrative_labels": illustrative_labels,
        "selection_reason": selection_reason,
    }


def profile_clusters_with_labels(
    dataset_id: str,
    dev_rows: list[ValidatedRow],
    group_by_row: dict[str, str],
    feature_names: tuple[str, ...],
    memberships: list[dict[str, Any]],
    label_column: str,
    method_name: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Join frozen cluster memberships one-to-one with development labels and compute profiles."""
    row_by_id = {r.row_id: r for r in dev_rows}
    if len(row_by_id) != len(dev_rows):
        raise ValueError(f"{dataset_id}: duplicate row_ids in development rows")

    mem_ids = [m["row_id"] for m in memberships]
    if len(set(mem_ids)) != len(mem_ids):
        raise ValueError(f"{dataset_id}: duplicate row_ids in frozen memberships")
    if set(mem_ids) != set(row_by_id):
        raise ValueError(f"{dataset_id}: membership row_ids do not match development row_ids")

    total_rows = len(dev_rows)
    total_positives = sum(int(r.target) for r in dev_rows)
    baseline_prevalence = float(total_positives / total_rows) if total_rows > 0 else 0.0

    grouped_rows: dict[int, list[ValidatedRow]] = {}
    for m in memberships:
        cid = int(m[label_column])
        grouped_rows.setdefault(cid, []).append(row_by_id[m["row_id"]])

    profile_rows: list[dict[str, Any]] = []
    reconciled_rows = 0
    reconciled_pos = 0

    for cid in sorted(grouped_rows.keys()):
        c_rows = grouped_rows[cid]
        c_count = len(c_rows)
        c_pos = sum(int(r.target) for r in c_rows)
        c_neg = c_count - c_pos
        c_prev = float(c_pos / c_count) if c_count > 0 else 0.0
        reconciled_rows += c_count
        reconciled_pos += c_pos

        group_counts = Counter(group_by_row[r.row_id] for r in c_rows)
        largest_gid, largest_g_rows = max(group_counts.items(), key=lambda kv: (kv[1], kv[0]))
        largest_g_share = float(largest_g_rows / c_count) if c_count > 0 else 0.0

        X_c = extract_feature_matrix(c_rows, len(feature_names))
        medians = {
            f"median_{fname}": float(np.nanmedian(X_c[:, idx]))
            for idx, fname in enumerate(feature_names)
        }

        rec: dict[str, Any] = {
            "dataset_id": dataset_id,
            "method": method_name,
            "cluster_id": int(cid),
            "is_noise": bool(cid == -1),
            "row_count": int(c_count),
            "fraction_of_dev": float(c_count / total_rows),
            "distinct_predictor_groups": len(group_counts),
            "largest_group_id": largest_gid,
            "largest_group_rows": int(largest_g_rows),
            "largest_group_share": largest_g_share,
            "defective_count": int(c_pos),
            "non_defective_count": int(c_neg),
            "defect_prevalence": c_prev,
            "project_baseline_prevalence": baseline_prevalence,
            "prevalence_ratio_vs_baseline": (
                float(c_prev / baseline_prevalence) if baseline_prevalence > 0.0 else 0.0
            ),
        }
        rec.update(medians)
        profile_rows.append(rec)

    if reconciled_rows != total_rows or reconciled_pos != total_positives:
        raise AssertionError(
            f"{dataset_id} {method_name} profile reconciliation failed: "
            f"rows {reconciled_rows}!={total_rows}, pos {reconciled_pos}!={total_positives}"
        )

    reconciliation = {
        "total_rows": total_rows,
        "reconciled_rows": reconciled_rows,
        "total_positives": total_positives,
        "reconciled_positives": reconciled_pos,
        "baseline_prevalence": baseline_prevalence,
        "reconciled": True,
    }
    return profile_rows, reconciliation


def run_clustering_experiment(
    datasets: list[str],
    run_id: str,
    paths: ResearchPaths | None = None,
    config_path: Path | None = None,
    verify_upstream_md5: bool = True,
) -> dict[str, Any]:
    """Execute Phase 08 K-means and DBSCAN clustering on development-only data."""
    resolved = paths or ResearchPaths.default()
    cfg, cfg_sha = load_clustering_config(config_path)
    run_dir = resolved.runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = run_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    dataset_summaries: dict[str, Any] = {}
    all_kmeans_fits: list[dict[str, Any]] = []
    all_kmeans_k: list[dict[str, Any]] = []
    all_dbscan_grid: list[dict[str, Any]] = []
    all_kmeans_profiles: list[dict[str, Any]] = []
    all_dbscan_profiles: list[dict[str, Any]] = []
    artifact_checksums: dict[str, str] = {}

    for ds_id in datasets:
        t0 = time.perf_counter()
        spec = get_dataset_spec(ds_id)
        part_manifest, dev_rows, group_by_row, folds_by_protocol = _load_development_inputs(
            ds_id, resolved, verify_upstream_md5=verify_upstream_md5
        )
        # Strict holdout boundary check and deterministic ordering
        dev_rows = sorted(dev_rows, key=lambda r: r.row_id)
        if {r.row_id for r in dev_rows} != set(folds_by_protocol["group_cv"].keys()):
            raise AssertionError(f"{ds_id}: development rows mismatch group_cv keys")

        X_scaled, prep_summary = fit_label_free_preprocessor(
            dev_rows,
            spec.expected_feature_names,
            apply_log1p_nonnegative=True,
        )

        km_res = run_kmeans_sweep(
            X_scaled,
            k_values=list(cfg["kmeans"]["k_values"]),
            seeds=list(cfg["kmeans"]["seeds"]),
            n_init=int(cfg["kmeans"]["n_init"]),
            max_iter=int(cfg["kmeans"]["max_iter"]),
        )
        for rec in km_res["per_fit_records"]:
            all_kmeans_fits.append({"dataset_id": ds_id, **rec})
        for rec in km_res["per_k_records"]:
            all_kmeans_k.append({"dataset_id": ds_id, **rec})

        db_res = run_dbscan_sweep(
            X_scaled,
            min_samples_grid=list(cfg["dbscan"]["min_samples_grid"]),
            percentiles=list(cfg["dbscan"]["eps_percentiles"]),
            quantile_method=str(cfg["dbscan"]["quantile_method"]),
            min_non_noise_coverage=float(
                cfg["dbscan"]["main_figure_selection_rule"]["min_non_noise_coverage"]
            ),
        )
        for rec in db_res["grid_records"]:
            all_dbscan_grid.append({"dataset_id": ds_id, **rec})

        # 2D PCA strictly for visualization
        pca = PCA(
            n_components=int(cfg["pca_visualization"]["n_components"]),
            random_state=int(cfg["pca_visualization"]["random_state"]),
        )
        X_pca = pca.fit_transform(X_scaled)
        pca_var = [float(v) for v in pca.explained_variance_ratio_]

        # Freeze label-free memberships BEFORE accessing defects
        db_active_labels = (
            db_res["selected_labels"]
            if db_res["selected_labels"] is not None
            else db_res["illustrative_labels"]
        )
        db_is_qualified = db_res["selected_labels"] is not None

        membership_rows: list[dict[str, Any]] = []
        pca_rows: list[dict[str, Any]] = []
        km_labels = km_res["selected_labels"]
        for idx, r in enumerate(dev_rows):
            km_c = int(km_labels[idx]) if km_labels is not None else -1
            db_c = int(db_active_labels[idx]) if db_active_labels is not None else -1
            membership_rows.append(
                {
                    "dataset_id": ds_id,
                    "row_id": r.row_id,
                    "kmeans_k": km_res["selected_k"],
                    "kmeans_seed": km_res["selected_seed"],
                    "kmeans_cluster": km_c,
                    "dbscan_is_qualified_main": bool(db_is_qualified),
                    "dbscan_cluster": db_c,
                }
            )
            pca_rows.append(
                {
                    "dataset_id": ds_id,
                    "row_id": r.row_id,
                    "pc1": float(X_pca[idx, 0]),
                    "pc2": float(X_pca[idx, 1]),
                    "kmeans_cluster": km_c,
                    "dbscan_cluster": db_c,
                }
            )

        mem_path = tables_dir / f"{ds_id}_memberships.csv"
        mem_sha = _write_csv(
            mem_path,
            membership_rows,
            [
                "dataset_id",
                "row_id",
                "kmeans_k",
                "kmeans_seed",
                "kmeans_cluster",
                "dbscan_is_qualified_main",
                "dbscan_cluster",
            ],
        )
        pca_path = tables_dir / f"{ds_id}_pca_coords.csv"
        pca_sha = _write_csv(
            pca_path,
            pca_rows,
            ["dataset_id", "row_id", "pc1", "pc2", "kmeans_cluster", "dbscan_cluster"],
        )
        kdist_path = tables_dir / f"{ds_id}_k_distances.csv"
        kdist_sha = _write_csv(
            kdist_path,
            db_res["kdist_rows"],
            ["min_samples", "sorted_index", "k_distance"],
        )

        # Persist and hash label-free artifacts before reading defects
        prep_path = run_dir / f"{ds_id}_preprocessing.json"
        prep_bytes = json.dumps(prep_summary, indent=2).encode("utf-8")
        prep_path.write_bytes(prep_bytes)
        prep_sha = compute_sha256(prep_bytes)

        artifact_checksums[f"tables/{ds_id}_memberships.csv"] = mem_sha
        artifact_checksums[f"tables/{ds_id}_pca_coords.csv"] = pca_sha
        artifact_checksums[f"tables/{ds_id}_k_distances.csv"] = kdist_sha
        artifact_checksums[f"{ds_id}_preprocessing.json"] = prep_sha

        # Re-verify frozen membership SHA before joining defects
        if compute_sha256(mem_path.read_bytes()) != mem_sha:
            raise AssertionError(f"{ds_id}: frozen membership checksum changed before label join")

        km_profiles, km_recon = profile_clusters_with_labels(
            ds_id,
            dev_rows,
            group_by_row,
            spec.expected_feature_names,
            membership_rows,
            label_column="kmeans_cluster",
            method_name=f"kmeans_k{km_res['selected_k']}_s{km_res['selected_seed']}",
        )
        all_kmeans_profiles.extend(km_profiles)

        db_method_tag = (
            f"dbscan_ms{db_res['selected_record']['min_samples']}_p{db_res['selected_record']['eps_percentile']}"
            if db_res["selected_record"] is not None
            else (
                f"dbscan_illustrative_ms{db_res['illustrative_record']['min_samples']}_p{db_res['illustrative_record']['eps_percentile']}"
                if db_res["illustrative_record"] is not None
                else "dbscan_none"
            )
        )
        db_profiles, db_recon = profile_clusters_with_labels(
            ds_id,
            dev_rows,
            group_by_row,
            spec.expected_feature_names,
            membership_rows,
            label_column="dbscan_cluster",
            method_name=db_method_tag,
        )
        all_dbscan_profiles.extend(db_profiles)

        elapsed_s = float(time.perf_counter() - t0)
        dataset_summaries[ds_id] = {
            "dataset_id": ds_id,
            "partition_manifest_sha256": part_manifest.get("protocol_sha256"),
            "n_dev_rows": len(dev_rows),
            "preprocessing": prep_summary,
            "kmeans": {
                "selected_k": km_res["selected_k"],
                "selected_seed": km_res["selected_seed"],
                "selected_k_summary": km_res["selected_k_summary"],
                "selection_reason": km_res["selection_reason"],
                "reconciliation": km_recon,
            },
            "dbscan": {
                "omitted_candidates": db_res["omitted_candidates"],
                "selected_record": db_res["selected_record"],
                "illustrative_record": db_res["illustrative_record"],
                "selection_reason": db_res["selection_reason"],
                "reconciliation": db_recon,
            },
            "pca_visualization": {
                "explained_variance_ratio": pca_var,
                "cumulative_explained_variance_2d": float(sum(pca_var)),
            },
            "elapsed_seconds": elapsed_s,
        }

    # Write combined tables
    if all_kmeans_fits:
        artifact_checksums["tables/kmeans_per_fit.csv"] = _write_csv(
            tables_dir / "kmeans_per_fit.csv",
            all_kmeans_fits,
            list(all_kmeans_fits[0].keys()),
        )
    if all_kmeans_k:
        artifact_checksums["tables/kmeans_by_k.csv"] = _write_csv(
            tables_dir / "kmeans_by_k.csv",
            all_kmeans_k,
            list(all_kmeans_k[0].keys()),
        )
    if all_dbscan_grid:
        artifact_checksums["tables/dbscan_grid.csv"] = _write_csv(
            tables_dir / "dbscan_grid.csv",
            all_dbscan_grid,
            list(all_dbscan_grid[0].keys()),
        )
    if all_kmeans_profiles:
        artifact_checksums["tables/kmeans_cluster_profiles.csv"] = _write_csv(
            tables_dir / "kmeans_cluster_profiles.csv",
            all_kmeans_profiles,
            list(all_kmeans_profiles[0].keys()),
        )
    if all_dbscan_profiles:
        artifact_checksums["tables/dbscan_cluster_profiles.csv"] = _write_csv(
            tables_dir / "dbscan_cluster_profiles.csv",
            all_dbscan_profiles,
            list(all_dbscan_profiles[0].keys()),
        )

    manifest = {
        "run_id": run_id,
        "phase": "08",
        "status": "completed",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "git_revision": _git_revision(resolved.root.parent),
        "config_sha256": cfg_sha,
        "environment": {
            "python_version": platform.python_version(),
            "sklearn_version": sklearn.__version__,
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
        },
        "datasets": dataset_summaries,
        "artifact_checksums": artifact_checksums,
    }
    manifest_path = run_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def compare_deterministic_clustering_runs(
    run_dir_a: Path,
    run_dir_b: Path,
    float_tol: float = 1e-12,
) -> dict[str, Any]:
    """Compare two Phase 08 clustering runs for deterministic reproducibility."""
    m_a = json.loads((run_dir_a / "run_manifest.json").read_text(encoding="utf-8"))
    m_b = json.loads((run_dir_b / "run_manifest.json").read_text(encoding="utf-8"))

    if m_a["config_sha256"] != m_b["config_sha256"]:
        raise AssertionError("Config SHA-256 mismatch between runs")

    table_files = sorted(
        k for k in m_a["artifact_checksums"] if k.startswith("tables/") and k.endswith(".csv")
    )
    max_float_diff = 0.0
    exact_hash_matches: list[str] = []
    numeric_tol_matches: list[str] = []

    for rel in table_files:
        pa = run_dir_a / rel
        pb = run_dir_b / rel
        if m_a["artifact_checksums"][rel] == m_b["artifact_checksums"][rel]:
            exact_hash_matches.append(rel)
            continue
        dfa = pd.read_csv(pa)
        dfb = pd.read_csv(pb)
        if list(dfa.columns) != list(dfb.columns) or len(dfa) != len(dfb):
            raise AssertionError(f"Schema/row mismatch in {rel}")
        for col in dfa.columns:
            if pd.api.types.is_bool_dtype(dfa[col]):
                if not dfa[col].equals(dfb[col]):
                    raise AssertionError(f"Boolean column mismatch in {rel}:{col}")
            elif pd.api.types.is_numeric_dtype(dfa[col]):
                a_vals = dfa[col].fillna(0.0).to_numpy(dtype=np.float64)
                b_vals = dfb[col].fillna(0.0).to_numpy(dtype=np.float64)
                diff = float(np.nanmax(np.abs(a_vals - b_vals))) if len(a_vals) > 0 else 0.0
                max_float_diff = max(max_float_diff, diff)
                if not np.allclose(a_vals, b_vals, rtol=float_tol, atol=float_tol):
                    raise AssertionError(f"Float diff {diff} exceeds tol={float_tol} in {rel}:{col}")
            else:
                if not dfa[col].fillna("").equals(dfb[col].fillna("")):
                    raise AssertionError(f"String column mismatch in {rel}:{col}")
        numeric_tol_matches.append(rel)

    return {
        "deterministic": True,
        "float_tolerance": float_tol,
        "max_float_diff": max_float_diff,
        "exact_hash_matches": len(exact_hash_matches),
        "numeric_tol_matches": len(numeric_tol_matches),
    }
