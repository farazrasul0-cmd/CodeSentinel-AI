"""Offline and data-backed tests for Phase 08 exploratory clustering."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score

from ml_engine.research.clustering import (
    compare_deterministic_clustering_runs,
    compute_k_distance_candidates,
    compute_safe_silhouette,
    fit_label_free_preprocessor,
    load_clustering_config,
    profile_clusters_with_labels,
    run_dbscan_sweep,
    run_kmeans_sweep,
)
from ml_engine.research.data.provenance import ResearchPaths, compute_sha256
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


def _repo_research_paths() -> ResearchPaths:
    repo_root = Path(__file__).resolve().parents[2]
    return ResearchPaths(root=repo_root / "research")


def _real_data_available(dataset_id: str) -> bool:
    paths = _repo_research_paths()
    spec = get_dataset_spec(dataset_id)
    raw_ok = (
        (paths.raw_dir / dataset_id / f"{dataset_id}.arff").exists()
        or (paths.raw_dir / dataset_id / spec.original_filename).exists()
        or (paths.raw_dir / f"{dataset_id}.arff").exists()
    )
    part_dir = paths.interim_dataset_dir(dataset_id) / "partitions"
    part_ok = (
        (paths.manifests_dir / f"{dataset_id}.partition.manifest.json").exists()
        and (part_dir / "primary_split.csv").exists()
        and (part_dir / "dev_group_cv_folds.csv").exists()
    )
    return raw_ok and part_ok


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
    X_dup = np.zeros((12, 2), dtype=np.float64)
    kdist_rows, candidates, omitted = compute_k_distance_candidates(
        X_dup, min_samples_grid=[5], percentiles=[80, 90, 95]
    )
    assert len(kdist_rows) == 12
    assert candidates == []
    assert len(omitted) == 3
    assert all(o["reason"] == "nonpositive_eps_from_duplicate_neighborhood" for o in omitted)


def test_kmeans_rejects_collapsed_fallback_when_no_k_has_all_seeds_valid() -> None:
    # Only two unique points with k=3 -> all 5 seeds collapse to <= 2 clusters
    X_two = np.array([[0.0, 0.0], [0.0, 0.0], [5.0, 5.0], [5.0, 5.0]], dtype=np.float64)
    km = run_kmeans_sweep(X_two, k_values=[3], seeds=[42, 43, 44, 45, 46], n_init=3)
    assert km["selected_k"] is None
    assert km["selected_seed"] is None
    assert km["selected_labels"] is None
    assert km["selection_reason"] == "no_k_with_all_seeds_valid"
    assert km["per_k_records"][0]["all_seeds_valid"] is False
    assert km["per_k_records"][0]["collapsed_seed_count"] == 5


def test_edge_cases_one_cluster_all_noise_and_undefined_silhouette() -> None:
    X = np.array([[0.0, 0.0], [0.1, 0.0], [0.0, 0.1], [0.1, 0.1]], dtype=np.float64)
    sil_one, reason_one = compute_safe_silhouette(X, np.zeros(4, dtype=int))
    assert sil_one is None
    assert reason_one == "fewer_than_2_clusters"

    sil_sing, reason_sing = compute_safe_silhouette(X, np.arange(4, dtype=int))
    assert sil_sing is None
    assert reason_sing == "n_clusters_equals_or_exceeds_n_rows"

    # One-cluster case: 6 points, min_samples=6 -> single cluster, 0 noise
    X_far = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [10.0, 10.0], [20.0, 20.0], [30.0, 30.0]])
    db_one = run_dbscan_sweep(
        X_far, min_samples_grid=[6], percentiles=[80], min_non_noise_coverage=0.80
    )
    assert db_one["grid_records"][0]["n_clusters_excl_noise"] == 1
    assert db_one["grid_records"][0]["noise_count"] == 0
    assert db_one["grid_records"][0]["silhouette_null_reason"] == "fewer_than_2_non_noise_clusters"
    assert db_one["selected_record"] is None

    # Actual all-noise branch: min_samples=7 > n_rows=6 -> 0 clusters, all 6 points noise
    db_all_noise = run_dbscan_sweep(
        X_far, min_samples_grid=[7], percentiles=[80], min_non_noise_coverage=0.80
    )
    rec = db_all_noise["grid_records"][0]
    assert rec["n_clusters_excl_noise"] == 0
    assert rec["noise_count"] == 6
    assert rec["non_noise_coverage"] == 0.0
    assert rec["non_noise_silhouette"] is None
    assert rec["silhouette_null_reason"] == "all_noise"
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


def _build_synthetic_run_pair(tmp_path: Path) -> tuple[Path, Path]:
    """Create two valid minimal Phase 08 run directories for strict comparator testing."""
    runs: list[Path] = []
    for name in ("run_a", "run_b"):
        rdir = tmp_path / name
        tdir = rdir / "tables"
        tdir.mkdir(parents=True)
        prep_bytes = json.dumps({"transformed_matrix_sha256": "abc"}).encode("utf-8")
        (rdir / "toy_preprocessing.json").write_bytes(prep_bytes)

        files_data: dict[str, str] = {
            "tables/toy_memberships.csv": "dataset_id,row_id,kmeans_k,kmeans_seed,kmeans_cluster,dbscan_is_qualified_main,dbscan_cluster\ntoy,r1,2,42,0,True,0\ntoy,r2,2,42,1,True,-1\n",
            "tables/toy_pca_coords.csv": "dataset_id,row_id,pc1,pc2,kmeans_cluster,dbscan_cluster\ntoy,r1,1.0,2.0,0,0\ntoy,r2,-1.0,-2.0,1,-1\n",
            "tables/toy_k_distances.csv": "min_samples,sorted_index,k_distance\n5,0,0.5\n",
            "tables/kmeans_per_fit.csv": "dataset_id,k,seed,silhouette\ntoy,2,42,0.5\n",
            "tables/kmeans_by_k.csv": "dataset_id,k,mean_silhouette,mean_inertia\ntoy,2,0.5,10.0\n",
            "tables/dbscan_grid.csv": "dataset_id,min_samples,eps_percentile,non_noise_silhouette\ntoy,5,80,\n",
            "tables/kmeans_cluster_profiles.csv": "dataset_id,cluster_id,row_count\ntoy,0,1\n",
            "tables/dbscan_cluster_profiles.csv": "dataset_id,cluster_id,row_count\ntoy,0,1\n",
        }
        checksums = {"toy_preprocessing.json": compute_sha256(prep_bytes)}
        for rel, content in files_data.items():
            raw = content.encode("utf-8")
            (rdir / rel).write_bytes(raw)
            checksums[rel] = compute_sha256(raw)

        manifest = {
            "run_id": name,
            "phase": "08",
            "status": "completed",
            "config_sha256": "cfg123",
            "datasets": {"toy": {"n_dev_rows": 2}},
            "artifact_checksums": checksums,
        }
        (rdir / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        runs.append(rdir)
    return runs[0], runs[1]


def test_compare_deterministic_runs_rejects_tampering_null_vs_zero_and_missing_files(tmp_path: Path) -> None:
    ra, rb = _build_synthetic_run_pair(tmp_path)
    res = compare_deterministic_clustering_runs(ra, rb)
    assert res["deterministic"] is True

    # 1. Missing declared file under stale manifest hash
    ra_miss, rb_miss = _build_synthetic_run_pair(tmp_path / "case_missing")
    (rb_miss / "tables/kmeans_per_fit.csv").unlink()
    with pytest.raises(FileNotFoundError):
        compare_deterministic_clustering_runs(ra_miss, rb_miss)

    # 2. Modified file under stale manifest hash
    ra_mod, rb_mod = _build_synthetic_run_pair(tmp_path / "case_stale_hash")
    (rb_mod / "tables/kmeans_by_k.csv").write_text(
        "dataset_id,k,mean_silhouette,mean_inertia\ntoy,2,0.5,999.0\n", encoding="utf-8"
    )
    with pytest.raises(AssertionError, match="checksum mismatch"):
        compare_deterministic_clustering_runs(ra_mod, rb_mod)

    # 3. Null vs zero rejection (valid hashes, different null masks)
    ra_null, rb_null = _build_synthetic_run_pair(tmp_path / "case_null_zero")
    zero_csv = b"dataset_id,min_samples,eps_percentile,non_noise_silhouette\ntoy,5,80,0.0\n"
    (rb_null / "tables/dbscan_grid.csv").write_bytes(zero_csv)
    mb = json.loads((rb_null / "run_manifest.json").read_text(encoding="utf-8"))
    mb["artifact_checksums"]["tables/dbscan_grid.csv"] = compute_sha256(zero_csv)
    (rb_null / "run_manifest.json").write_text(json.dumps(mb), encoding="utf-8")
    with pytest.raises(AssertionError, match="Missing-value mask mismatch"):
        compare_deterministic_clustering_runs(ra_null, rb_null)

    # 4. Incomplete status rejected
    ra_inc, rb_inc = _build_synthetic_run_pair(tmp_path / "case_incomplete")
    mb_inc = json.loads((rb_inc / "run_manifest.json").read_text(encoding="utf-8"))
    mb_inc["status"] = "running"
    (rb_inc / "run_manifest.json").write_text(json.dumps(mb_inc), encoding="utf-8")
    with pytest.raises(AssertionError, match="status == 'completed'"):
        compare_deterministic_clustering_runs(ra_inc, rb_inc)

    # 5. Extra / missing artifact keys rejected
    ra_keys, rb_keys = _build_synthetic_run_pair(tmp_path / "case_keys")
    mb_keys = json.loads((rb_keys / "run_manifest.json").read_text(encoding="utf-8"))
    mb_keys["artifact_checksums"].pop("tables/kmeans_per_fit.csv")
    (rb_keys / "run_manifest.json").write_text(json.dumps(mb_keys), encoding="utf-8")
    with pytest.raises(AssertionError, match="Artifact key set mismatch"):
        compare_deterministic_clustering_runs(ra_keys, rb_keys)

    # 5b. Unexpected extra artifact key listed in BOTH manifests rejected
    ra_extra, rb_extra = _build_synthetic_run_pair(tmp_path / "case_extra_both")
    for rdir_x in (ra_extra, rb_extra):
        extra_bytes = b"col\n1\n"
        (rdir_x / "tables/unexpected_extra.csv").write_bytes(extra_bytes)
        mx = json.loads((rdir_x / "run_manifest.json").read_text(encoding="utf-8"))
        mx["artifact_checksums"]["tables/unexpected_extra.csv"] = compute_sha256(extra_bytes)
        (rdir_x / "run_manifest.json").write_text(json.dumps(mx), encoding="utf-8")
    with pytest.raises(AssertionError, match="Unexpected undeclared artifact keys"):
        compare_deterministic_clustering_runs(ra_extra, rb_extra)

    # 6. Genuine float tolerance (within 1e-12 passes; > 1e-12 fails)
    ra_tol, rb_tol = _build_synthetic_run_pair(tmp_path / "case_tol")
    ok_csv = b"dataset_id,k,mean_silhouette,mean_inertia\ntoy,2,0.5,10.000000000001\n"
    (rb_tol / "tables/kmeans_by_k.csv").write_bytes(ok_csv)
    mb_tol = json.loads((rb_tol / "run_manifest.json").read_text(encoding="utf-8"))
    mb_tol["artifact_checksums"]["tables/kmeans_by_k.csv"] = compute_sha256(ok_csv)
    (rb_tol / "run_manifest.json").write_text(json.dumps(mb_tol), encoding="utf-8")
    assert compare_deterministic_clustering_runs(ra_tol, rb_tol, float_tol=1e-12)["deterministic"] is True

    bad_csv = b"dataset_id,k,mean_silhouette,mean_inertia\ntoy,2,0.5,10.0001\n"
    (rb_tol / "tables/kmeans_by_k.csv").write_bytes(bad_csv)
    mb_tol["artifact_checksums"]["tables/kmeans_by_k.csv"] = compute_sha256(bad_csv)
    (rb_tol / "run_manifest.json").write_text(json.dumps(mb_tol), encoding="utf-8")
    with pytest.raises(AssertionError, match="exceeds tol"):
        compare_deterministic_clustering_runs(ra_tol, rb_tol, float_tol=1e-12)


def test_corrupted_or_partial_inputs_fail_explicitly(tmp_path: Path) -> None:
    paths = ResearchPaths(root=tmp_path / "research")
    paths.manifests_dir.mkdir(parents=True)
    # Write manifest without raw ARFF or partition CSV -> must fail explicitly
    (paths.manifests_dir / "kc1.partition.manifest.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        _load_development_inputs("kc1", paths, verify_upstream_md5=False)


def test_offline_label_permutation_invariance_fixture() -> None:
    rng = np.random.default_rng(7)
    base_rows = [
        _make_row(f"r{i:02d}", tuple(float(v) for v in rng.uniform(1.0, 20.0, size=4)), int(i % 2))
        for i in range(30)
    ]
    perm_targets = rng.permutation([r.target for r in base_rows])
    perm_rows = [_make_row(r.row_id, r.features, int(t)) for r, t in zip(base_rows, perm_targets, strict=True)]

    feats = ("f1", "f2", "f3", "f4")
    X1, s1 = fit_label_free_preprocessor(base_rows, feats)
    X2, s2 = fit_label_free_preprocessor(perm_rows, feats)
    assert s1["transformed_matrix_sha256"] == s2["transformed_matrix_sha256"]
    km1 = run_kmeans_sweep(X1, k_values=[2, 3], seeds=[42, 43, 44, 45, 46])
    km2 = run_kmeans_sweep(X2, k_values=[2, 3], seeds=[42, 43, 44, 45, 46])
    assert km1["selected_k"] == km2["selected_k"]
    assert adjusted_rand_score(km1["selected_labels"], km2["selected_labels"]) == pytest.approx(1.0)


@pytest.mark.parametrize("dataset_id", ["kc1", "jm1"])
def test_label_permutation_invariance_frozen_config_on_real_datasets(dataset_id: str) -> None:
    if not _real_data_available(dataset_id):
        pytest.skip(f"{dataset_id} raw/interim data not present in clean offline checkout")

    paths = _repo_research_paths()
    cfg, _ = load_clustering_config(paths.configs_dir / "clustering_v1.json")
    spec = get_dataset_spec(dataset_id)
    assert len(spec.expected_feature_names) == 21
    assert spec.expected_feature_names == NASA_MCCABE_HALSTEAD_FEATURES

    _, dev_rows, _, folds_by_proto = _load_development_inputs(dataset_id, paths, verify_upstream_md5=True)
    dev_rows = sorted(dev_rows, key=lambda r: r.row_id)
    expected_count = 1687 if dataset_id == "kc1" else 8707
    assert len(dev_rows) == expected_count
    assert {r.row_id for r in dev_rows} == set(folds_by_proto["group_cv"].keys())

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

    km_orig = run_kmeans_sweep(
        X_orig,
        k_values=list(cfg["kmeans"]["k_values"]),
        seeds=list(cfg["kmeans"]["seeds"]),
        n_init=int(cfg["kmeans"]["n_init"]),
    )
    km_perm = run_kmeans_sweep(
        X_perm,
        k_values=list(cfg["kmeans"]["k_values"]),
        seeds=list(cfg["kmeans"]["seeds"]),
        n_init=int(cfg["kmeans"]["n_init"]),
    )
    assert km_orig["selected_k"] == km_perm["selected_k"]
    assert km_orig["selected_seed"] == km_perm["selected_seed"]
    assert np.array_equal(km_orig["selected_labels"], km_perm["selected_labels"])

    db_orig = run_dbscan_sweep(
        X_orig,
        min_samples_grid=list(cfg["dbscan"]["min_samples_grid"]),
        percentiles=list(cfg["dbscan"]["eps_percentiles"]),
        quantile_method=str(cfg["dbscan"]["quantile_method"]),
        min_non_noise_coverage=float(cfg["dbscan"]["main_figure_selection_rule"]["min_non_noise_coverage"]),
    )
    db_perm = run_dbscan_sweep(
        X_perm,
        min_samples_grid=list(cfg["dbscan"]["min_samples_grid"]),
        percentiles=list(cfg["dbscan"]["eps_percentiles"]),
        quantile_method=str(cfg["dbscan"]["quantile_method"]),
        min_non_noise_coverage=float(cfg["dbscan"]["main_figure_selection_rule"]["min_non_noise_coverage"]),
    )
    assert db_orig["selected_record"] == db_perm["selected_record"]
    assert db_orig["selected_record"]["min_samples"] == 20
    assert np.array_equal(db_orig["selected_labels"], db_perm["selected_labels"])
    assert np.array_equal(db_orig["selected_labels"] == -1, db_perm["selected_labels"] == -1)


def test_completed_phase08_v2_run_artifacts_and_reconciliation() -> None:
    paths = _repo_research_paths()
    r_v2 = paths.runs_dir / "phase08-dev-v2"
    r_repro = paths.runs_dir / "phase08-dev-v2-repro"
    if not (r_v2 / "run_manifest.json").exists():
        pytest.skip("phase08-dev-v2 run not present in clean offline checkout")
    manifest = json.loads((r_v2 / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "completed"
    assert manifest["supersedes_run_id"] == "phase08-dev"
    assert manifest["datasets"]["kc1"]["kmeans"]["reconciliation"]["reconciled_positives"] == 261
    assert manifest["datasets"]["jm1"]["kmeans"]["reconciliation"]["reconciled_positives"] == 1684
    assert manifest["datasets"]["kc1"]["dbscan"]["reconciliation"]["reconciled_positives"] == 261
    assert manifest["datasets"]["jm1"]["dbscan"]["reconciliation"]["reconciled_positives"] == 1684
    if (r_repro / "run_manifest.json").exists():
        repro = compare_deterministic_clustering_runs(r_v2, r_repro)
        assert repro["deterministic"] is True
