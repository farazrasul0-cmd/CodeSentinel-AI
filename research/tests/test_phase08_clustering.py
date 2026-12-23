"""Offline unit and integration tests for Phase 08 exploratory clustering."""

from __future__ import annotations

import json

import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score

from ml_engine.research.clustering import (
    compute_k_distance_candidates,
    compute_safe_silhouette,
    fit_label_free_preprocessor,
    profile_clusters_with_labels,
    run_dbscan_sweep,
    run_kmeans_sweep,
)
from ml_engine.research.data.provenance import ResearchPaths
from ml_engine.research.data.registry import (
    NASA_MCCABE_HALSTEAD_FEATURES,
    get_dataset_spec,
)
from ml_engine.research.data.validation import ValidatedRow
from ml_engine.research.experiments import _load_development_inputs


def _make_row(row_id: str, features: tuple[float | None, ...], defects: int) -> ValidatedRow:
    return ValidatedRow(
        source_row_index=0,
        row_id=row_id,
        raw_target=str(bool(defects)).lower(),
        target=defects,
        features=features,
        invalid_numeric_fields=(),
        infinite_fields=(),
        negative_fields=(),
    )


def test_label_free_preprocessor_handles_missing_constants_and_nonnegative_log1p() -> None:
    feat_names = ("f_const", "f_miss", "f_var")
    rows = [
        _make_row("r1", (5.0, None, 1.0), defects=0),
        _make_row("r2", (5.0, 2.0, 10.0), defects=1),
        _make_row("r3", (5.0, 4.0, 20.0), defects=0),
        _make_row("r4", (5.0, 6.0, 30.0), defects=1),
    ]
    X_scaled, summary = fit_label_free_preprocessor(rows, feat_names, apply_log1p_nonnegative=True)
    assert summary["removed_constant_features"] == ["f_const"]
    assert summary["retained_features"] == ["f_miss", "f_var"]
    assert summary["missing_counts"]["f_miss"] == 1
    assert summary["imputation_medians"]["f_miss"] == pytest.approx(4.0)
    assert summary["log1p_applied_features"] == ["f_miss", "f_var"]
    assert X_scaled.shape == (4, 2)
    assert np.allclose(np.mean(X_scaled, axis=0), 0.0, atol=1e-12)


def test_duplicate_vectors_preserved_and_zero_eps_omitted() -> None:
    # 12 identical points -> 5-NN distance is 0.0 for every point
    X_dup = np.zeros((12, 2), dtype=np.float64)
    kdist_rows, candidates, omitted = compute_k_distance_candidates(
        X_dup, min_samples_grid=[5], percentiles=[80, 90, 95]
    )
    assert len(kdist_rows) == 12
    assert candidates == []
    assert len(omitted) == 3
    assert all(o["reason"] == "nonpositive_eps_from_duplicate_neighborhood" for o in omitted)


def test_edge_cases_one_cluster_all_noise_and_undefined_silhouette() -> None:
    X = np.array([[0.0, 0.0], [0.1, 0.0], [0.0, 0.1], [0.1, 0.1]], dtype=np.float64)
    sil_one, reason_one = compute_safe_silhouette(X, np.zeros(4, dtype=int))
    assert sil_one is None
    assert reason_one == "fewer_than_2_clusters"

    sil_sing, reason_sing = compute_safe_silhouette(X, np.arange(4, dtype=int))
    assert sil_sing is None
    assert reason_sing == "n_clusters_equals_or_exceeds_n_rows"

    # DBSCAN with tiny eps on well-separated points -> all noise
    X_far = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [10.0, 10.0], [20.0, 20.0], [30.0, 30.0]])
    # Check explicit all-noise via min_samples > n_rows
    db_all_noise = run_dbscan_sweep(
        X_far, min_samples_grid=[6], percentiles=[80], min_non_noise_coverage=0.80
    )
    assert db_all_noise["selected_record"] is None


def test_kmeans_deterministic_selection_and_dbscan_coverage_rule() -> None:
    rng = np.random.default_rng(42)
    c1 = rng.normal(loc=-4.0, scale=0.2, size=(20, 2))
    c2 = rng.normal(loc=4.0, scale=0.2, size=(20, 2))
    X = np.vstack([c1, c2])

    km1 = run_kmeans_sweep(X, k_values=[2, 3], seeds=[42, 43, 44, 45, 46])
    km2 = run_kmeans_sweep(X, k_values=[2, 3], seeds=[42, 43, 44, 45, 46])
    assert km1["selected_k"] == 2
    assert km1["selected_seed"] == km2["selected_seed"]
    assert np.array_equal(km1["selected_labels"], km2["selected_labels"])

    db = run_dbscan_sweep(X, min_samples_grid=[5], percentiles=[80, 90, 95], min_non_noise_coverage=0.80)
    assert db["selected_record"] is not None
    assert db["selected_record"]["n_clusters_excl_noise"] == 2
    assert db["selected_record"]["non_noise_coverage"] >= 0.80


def test_profile_reconciliation_and_noise_separation() -> None:
    rows = [
        _make_row("r1", (1.0, 2.0), defects=1),
        _make_row("r2", (1.0, 2.0), defects=0),
        _make_row("r3", (5.0, 6.0), defects=1),
        _make_row("r4", (9.0, 9.0), defects=0),
    ]
    group_by_row = {"r1": "g1", "r2": "g1", "r3": "g2", "r4": "g3"}
    memberships = [
        {"row_id": "r1", "dbscan_cluster": 0},
        {"row_id": "r2", "dbscan_cluster": 0},
        {"row_id": "r3", "dbscan_cluster": 1},
        {"row_id": "r4", "dbscan_cluster": -1},
    ]
    profiles, recon = profile_clusters_with_labels(
        "toy", rows, group_by_row, ("f1", "f2"), memberships, "dbscan_cluster", "dbscan"
    )
    assert recon["reconciled"] is True
    assert recon["reconciled_rows"] == 4
    assert recon["reconciled_positives"] == 2
    noise_prof = next(p for p in profiles if p["cluster_id"] == -1)
    assert noise_prof["is_noise"] is True
    assert noise_prof["row_count"] == 1


@pytest.mark.parametrize("dataset_id", ["kc1", "jm1"])
def test_label_permutation_invariance_and_holdout_exclusion_on_real_datasets(dataset_id: str) -> None:
    paths = ResearchPaths.default()
    if not (paths.manifests_dir / f"{dataset_id}.partition.manifest.json").exists():
        pytest.skip(f"{dataset_id} real dataset not present locally")

    spec = get_dataset_spec(dataset_id)
    assert len(spec.expected_feature_names) == 21
    assert spec.expected_feature_names == NASA_MCCABE_HALSTEAD_FEATURES

    _, dev_rows, _, folds_by_proto = _load_development_inputs(dataset_id, paths, verify_upstream_md5=True)
    dev_rows = sorted(dev_rows, key=lambda r: r.row_id)
    expected_count = 1687 if dataset_id == "kc1" else 8707
    assert len(dev_rows) == expected_count
    assert {r.row_id for r in dev_rows} == set(folds_by_proto["group_cv"].keys())

    # Permute defects labels across development rows
    rng = np.random.default_rng(123)
    permuted_defects = rng.permutation([r.target for r in dev_rows])
    perm_rows = [
        ValidatedRow(
            source_row_index=r.source_row_index,
            row_id=r.row_id,
            raw_target=str(bool(int(d))).lower(),
            target=int(d),
            features=r.features,
            invalid_numeric_fields=r.invalid_numeric_fields,
            infinite_fields=r.infinite_fields,
            negative_fields=r.negative_fields,
        )
        for r, d in zip(dev_rows, permuted_defects, strict=True)
    ]

    X_orig, sum_orig = fit_label_free_preprocessor(dev_rows, spec.expected_feature_names)
    X_perm, sum_perm = fit_label_free_preprocessor(perm_rows, spec.expected_feature_names)
    assert sum_orig["transformed_matrix_sha256"] == sum_perm["transformed_matrix_sha256"]
    assert np.array_equal(X_orig, X_perm)

    km_orig = run_kmeans_sweep(X_orig, k_values=[2, 3], seeds=[42, 43, 44, 45, 46])
    km_perm = run_kmeans_sweep(X_perm, k_values=[2, 3], seeds=[42, 43, 44, 45, 46])
    assert km_orig["selected_k"] == km_perm["selected_k"]
    assert km_orig["selected_seed"] == km_perm["selected_seed"]
    assert adjusted_rand_score(km_orig["selected_labels"], km_perm["selected_labels"]) == pytest.approx(1.0)

    db_orig = run_dbscan_sweep(X_orig, min_samples_grid=[10], percentiles=[90], min_non_noise_coverage=0.80)
    db_perm = run_dbscan_sweep(X_perm, min_samples_grid=[10], percentiles=[90], min_non_noise_coverage=0.80)
    assert db_orig["grid_records"] == db_perm["grid_records"]


def test_completed_phase08_run_artifacts_and_reconciliation() -> None:
    run_dir = ResearchPaths.default().runs_dir / "phase08-dev"
    manifest_path = run_dir / "run_manifest.json"
    if not manifest_path.exists():
        pytest.skip("phase08-dev run not yet generated")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["status"] == "completed"
    assert manifest["datasets"]["kc1"]["kmeans"]["reconciliation"]["reconciled_positives"] == 261
    assert manifest["datasets"]["jm1"]["kmeans"]["reconciliation"]["reconciled_positives"] == 1684
    assert manifest["datasets"]["kc1"]["dbscan"]["reconciliation"]["reconciled_positives"] == 261
    assert manifest["datasets"]["jm1"]["dbscan"]["reconciliation"]["reconciled_positives"] == 1684
