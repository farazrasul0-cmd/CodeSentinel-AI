"""Offline integration tests for the Phase 09 read-only FastAPI research router."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient

from app.api.v1.endpoints.research import EXPECTED_SCHEMA_VERSION, get_research_db_path
from app.api.v1.endpoints.research_final import EXPECTED_FINAL_SCHEMA_VERSION, get_final_db_path
from app.main import app


def _seed_test_warehouse(db_path: Path, *, has_clustering: bool = False) -> None:
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        f"""
        PRAGMA foreign_keys = ON;
        CREATE TABLE schema_metadata (schema_version TEXT PRIMARY KEY, created_at TEXT NOT NULL);
        INSERT INTO schema_metadata VALUES ('{EXPECTED_SCHEMA_VERSION}', '2026-12-23T00:00:00Z');

        CREATE TABLE dim_collections (
            collection_id TEXT PRIMARY KEY, collection_version TEXT NOT NULL, status TEXT NOT NULL,
            evidence_scope TEXT NOT NULL, holdout_excluded INTEGER NOT NULL, has_clustering INTEGER NOT NULL,
            manifest_sha256 TEXT NOT NULL, expected_counts_json TEXT NOT NULL, logical_content_sha256 TEXT NOT NULL,
            created_at TEXT NOT NULL, description TEXT NOT NULL
        );
        INSERT INTO dim_collections VALUES
            ('dev-test', '1.0.0', 'completed', 'development_only', 1, {1 if has_clustering else 0}, 'sha1', '{{}}', 'log1', '2026-12-23T00:00:00Z', 'test'),
            ('draft-wip', '1.0.0', 'running', 'development_only', 1, 0, 'sha2', '{{}}', 'log2', '2026-12-23T00:00:00Z', 'wip');

        CREATE TABLE dim_component_runs (
            collection_id TEXT NOT NULL, stage TEXT NOT NULL, run_id TEXT NOT NULL,
            manifest_filename TEXT NOT NULL, manifest_sha256 TEXT NOT NULL, status TEXT NOT NULL,
            code_revision TEXT NOT NULL, source_digest TEXT, supersedes_run_id TEXT,
            source_oof_run_id TEXT, reused_shap_from_run_id TEXT, config_sha256 TEXT NOT NULL, created_at TEXT NOT NULL,
            PRIMARY KEY (collection_id, stage)
        );
        INSERT INTO dim_component_runs VALUES
            ('dev-test', 'phase05', 'p05', 'experiment_manifest.json', 'm5', 'completed', 'rev1', NULL, NULL, NULL, NULL, 'cfg5', '2026-12-23T00:00:00Z');

        CREATE TABLE dim_artifact_digests (
            collection_id TEXT NOT NULL, stage TEXT NOT NULL, run_id TEXT NOT NULL,
            relative_path TEXT NOT NULL, sha256 TEXT NOT NULL, byte_size INTEGER NOT NULL,
            PRIMARY KEY (collection_id, stage, relative_path)
        );
        CREATE TABLE dim_datasets (
            collection_id TEXT NOT NULL, dataset_id TEXT NOT NULL, dataset_name TEXT NOT NULL,
            openml_id INTEGER NOT NULL, dataset_version INTEGER NOT NULL, raw_sha256 TEXT NOT NULL,
            raw_row_count INTEGER NOT NULL, valid_row_count INTEGER NOT NULL, dev_row_count INTEGER NOT NULL,
            dev_positive_count INTEGER NOT NULL, dev_group_count INTEGER NOT NULL, holdout_locked_row_count INTEGER NOT NULL,
            partition_manifest_git_sha256 TEXT, partition_manifest_disk_sha256 TEXT NOT NULL,
            protocol_sha256 TEXT NOT NULL, audit_missing_cells INTEGER,
            audit_repeated_group_rows INTEGER, audit_conflicting_groups INTEGER,
            audit_availability_reason TEXT,
            PRIMARY KEY (collection_id, dataset_id)
        );
        INSERT INTO dim_datasets VALUES
            ('dev-test', 'kc1', 'kc1', 1067, 1, 'rawsha', 2109, 2109, 1687, 261, 955, 422, NULL, 'pmsha', 'psha', 0, 1094, 20, NULL);

        CREATE TABLE dim_protocols (
            collection_id TEXT NOT NULL, protocol_id TEXT NOT NULL, protocol_sha256 TEXT NOT NULL,
            is_primary INTEGER NOT NULL, description TEXT NOT NULL,
            PRIMARY KEY (collection_id, protocol_id)
        );
        INSERT INTO dim_protocols VALUES ('dev-test', 'group_cv', 'psha', 1, 'Primary');

        CREATE TABLE fact_model_summaries (
            collection_id TEXT NOT NULL, run_id TEXT NOT NULL, dataset_id TEXT NOT NULL,
            protocol_id TEXT NOT NULL, model_id TEXT NOT NULL, display_name TEXT NOT NULL,
            score_type TEXT NOT NULL, positive_prevalence REAL NOT NULL, n_folds INTEGER NOT NULL,
            total_val_samples INTEGER NOT NULL, total_positives INTEGER NOT NULL,
            total_tp INTEGER NOT NULL, total_fp INTEGER NOT NULL, total_tn INTEGER NOT NULL, total_fn INTEGER NOT NULL,
            mean_fit_time_s REAL NOT NULL, mean_pred_time_s REAL NOT NULL, total_fit_time_s REAL NOT NULL, total_pred_time_s REAL NOT NULL,
            average_precision_mean REAL NOT NULL, average_precision_std REAL NOT NULL, roc_auc_mean REAL, roc_auc_std REAL,
            accuracy_mean REAL NOT NULL, accuracy_std REAL NOT NULL, balanced_accuracy_mean REAL NOT NULL, balanced_accuracy_std REAL NOT NULL,
            precision_mean REAL NOT NULL, precision_std REAL NOT NULL, recall_mean REAL NOT NULL, recall_std REAL NOT NULL,
            f1_mean REAL NOT NULL, f1_std REAL NOT NULL, mcc_mean REAL NOT NULL, mcc_std REAL NOT NULL,
            pooled_average_precision REAL NOT NULL, pooled_roc_auc REAL, pooled_f1 REAL NOT NULL,
            pooled_precision REAL NOT NULL, pooled_recall REAL NOT NULL, pooled_mcc REAL NOT NULL, rank_by_mean_ap INTEGER NOT NULL,
            PRIMARY KEY (collection_id, run_id, dataset_id, protocol_id, model_id)
        );
        INSERT INTO fact_model_summaries VALUES
            ('dev-test', 'p05', 'kc1', 'group_cv', 'M5_RandomForest', 'RF', 'probability', 0.15, 10, 1687, 261, 80, 93, 1333, 181,
             0.1, 0.01, 1.0, 0.1, 0.47, 0.06, 0.78, 0.04, 0.83, 0.02, 0.62, 0.03, 0.50, 0.08, 0.3067, 0.06, 0.36, 0.07, 0.29, 0.07,
             0.45, 0.77, 0.3687, 0.4624, 0.3065, 0.29, 1);

        CREATE TABLE fact_model_fold_metrics (
            collection_id TEXT NOT NULL, run_id TEXT NOT NULL, dataset_id TEXT NOT NULL,
            protocol_id TEXT NOT NULL, model_id TEXT NOT NULL, fold INTEGER NOT NULL,
            tp INTEGER NOT NULL, fp INTEGER NOT NULL, tn INTEGER NOT NULL, fn INTEGER NOT NULL,
            PRIMARY KEY (collection_id, run_id, dataset_id, protocol_id, model_id, fold)
        );
        INSERT INTO fact_model_fold_metrics VALUES ('dev-test', 'p05', 'kc1', 'group_cv', 'M5_RandomForest', 0, 80, 93, 1333, 181);

        CREATE VIEW vw_model_comparison_rollup AS
        SELECT f.collection_id, f.run_id, f.dataset_id, f.protocol_id, f.model_id,
               SUM(f.tp) AS sum_tp, SUM(f.fp) AS sum_fp, SUM(f.tn) AS sum_tn, SUM(f.fn) AS sum_fn,
               CAST(SUM(f.tp) AS REAL) / NULLIF(SUM(f.tp) + SUM(f.fp), 0) AS recomputed_pooled_precision,
               CAST(SUM(f.tp) AS REAL) / NULLIF(SUM(f.tp) + SUM(f.fn), 0) AS recomputed_pooled_recall
        FROM fact_model_fold_metrics f GROUP BY f.collection_id, f.run_id, f.dataset_id, f.protocol_id, f.model_id;

        CREATE TABLE fact_protocol_comparison (collection_id TEXT NOT NULL, dataset_id TEXT NOT NULL, model_id TEXT NOT NULL);
        CREATE TABLE fact_oof_predictions (
            collection_id TEXT NOT NULL, dataset_id TEXT NOT NULL, row_id TEXT NOT NULL, group_id TEXT NOT NULL,
            fold INTEGER NOT NULL, model_id TEXT NOT NULL, protocol_id TEXT NOT NULL, true_target INTEGER NOT NULL,
            pred_target INTEGER NOT NULL, positive_score REAL NOT NULL, score_type TEXT NOT NULL, train_group_overlap INTEGER NOT NULL
        );
        INSERT INTO fact_oof_predictions VALUES ('dev-test', 'kc1', 'kc1:v1:row:000001', 'g1', 0, 'M5_RandomForest', 'group_cv', 1, 1, 0.9, 'probability', 0);
        """
    )
    conn.commit()
    conn.close()


def test_missing_and_incompatible_warehouse_return_503_without_creating_file(tmp_path: Path) -> None:
    missing_db = tmp_path / "does_not_exist.sqlite3"
    app.dependency_overrides[get_research_db_path] = lambda: missing_db
    try:
        client = TestClient(app)
        resp = client.get("/api/v1/research/collections")
        assert resp.status_code == 503
        assert resp.json()["detail"]["error"] == "research_store_unavailable"
        assert not missing_db.exists()

        bad_db = tmp_path / "bad_schema.sqlite3"
        conn = sqlite3.connect(str(bad_db))
        conn.execute("CREATE TABLE schema_metadata (schema_version TEXT PRIMARY KEY)")
        conn.execute("INSERT INTO schema_metadata VALUES ('research-warehouse-v1.0')")
        conn.commit()
        conn.close()
        app.dependency_overrides[get_research_db_path] = lambda: bad_db
        resp2 = client.get("/api/v1/research/collections")
        assert resp2.status_code == 503
        assert resp2.json()["detail"]["error"] == "incompatible_research_schema"
    finally:
        app.dependency_overrides.clear()


def test_read_only_research_api_filtering_pagination_and_existing_routes(tmp_path: Path) -> None:
    db_path = tmp_path / "test_wh.sqlite3"
    _seed_test_warehouse(db_path, has_clustering=False)
    app.dependency_overrides[get_research_db_path] = lambda: db_path
    try:
        client = TestClient(app)
        # Only completed collection exposed
        cols = client.get("/api/v1/research/collections")
        assert cols.status_code == 200
        assert [c["collection_id"] for c in cols.json()["collections"]] == ["dev-test"]

        # Draft/unknown collection -> 404
        assert client.get("/api/v1/research/collections/draft-wip/provenance").status_code == 404
        assert client.get("/api/v1/research/collections/unknown/provenance").status_code == 404

        # Invalid filters -> 400
        assert client.get("/api/v1/research/collections/dev-test/models/comparison?dataset_id=bad").status_code == 400
        assert client.get("/api/v1/research/collections/dev-test/models/comparison?protocol_id=bad").status_code == 400
        assert client.get("/api/v1/research/collections/dev-test/models/comparison?sort_by=DROP_TABLE").status_code == 400

        # Model comparison + pooled counts
        cmp_r = client.get("/api/v1/research/collections/dev-test/models/comparison?dataset_id=kc1")
        assert cmp_r.status_code == 200
        assert cmp_r.json()["summaries"][0]["sum_tp"] == 80

        # Bounded OOF pagination
        oof_r = client.get("/api/v1/research/collections/dev-test/models/oof?limit=1&offset=0")
        assert oof_r.status_code == 200
        assert oof_r.json()["total"] == 1

        # Optional clustering absent -> clean available=False
        cl_r = client.get("/api/v1/research/collections/dev-test/clusters")
        assert cl_r.status_code == 200
        assert cl_r.json()["available"] is False
        assert cl_r.json()["reason"] == "clustering_not_included_in_collection"

        # No filesystem paths leaked in provenance
        prov_r = client.get("/api/v1/research/collections/dev-test/provenance")
        assert prov_r.status_code == 200
        assert "sqlite3" not in prov_r.text

        # Existing benchmark route unaffected & attempted writes rejected
        assert client.get("/api/v1/benchmarks/experiments").status_code == 200
        assert client.post("/api/v1/research/collections").status_code == 405
        assert client.delete("/api/v1/research/collections/dev-test/provenance").status_code == 405
    finally:
        app.dependency_overrides.clear()


def _seed_final_test_warehouse(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        f"""
        CREATE TABLE schema_metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        INSERT INTO schema_metadata VALUES ('schema_version', '{EXPECTED_FINAL_SCHEMA_VERSION}');

        CREATE TABLE final_runs (
            run_id TEXT PRIMARY KEY, schema_version TEXT NOT NULL, status TEXT NOT NULL,
            evidence_scope TEXT NOT NULL, freeze_sha256 TEXT NOT NULL,
            freeze_git_commit TEXT NOT NULL, manifest_sha256 TEXT NOT NULL, created_at_utc TEXT NOT NULL
        );
        INSERT INTO final_runs VALUES (
            'phase11-final-test', '{EXPECTED_FINAL_SCHEMA_VERSION}', 'completed',
            'final_holdout', 'freeze123', 'commit123', 'manifest123', '2026-12-24T00:00:00Z'
        );

        CREATE TABLE final_model_metrics (
            run_id TEXT NOT NULL, dataset_id TEXT NOT NULL, model_id TEXT NOT NULL,
            display_name TEXT NOT NULL, score_type TEXT NOT NULL, is_selected_model INTEGER NOT NULL,
            n_samples INTEGER NOT NULL, positive_count INTEGER NOT NULL, negative_count INTEGER NOT NULL,
            positive_prevalence REAL NOT NULL, tp INTEGER NOT NULL, fp INTEGER NOT NULL,
            tn INTEGER NOT NULL, fn INTEGER NOT NULL, average_precision REAL, roc_auc REAL,
            accuracy REAL, balanced_accuracy REAL, precision REAL NOT NULL, recall REAL NOT NULL,
            f1 REAL NOT NULL, mcc REAL NOT NULL, fit_time_s REAL NOT NULL, pred_time_s REAL NOT NULL,
            PRIMARY KEY (run_id, dataset_id, model_id)
        );
        INSERT INTO final_model_metrics VALUES (
            'phase11-final-test', 'kc1', 'M5_RandomForest', 'Random Forest', 'predict_proba', 1,
            422, 65, 357, 0.154028, 23, 18, 339, 42, 0.471181, 0.8351,
            0.85782, 0.6517, 0.560976, 0.353846, 0.433962, 0.369819, 0.12, 0.01
        );

        CREATE TABLE final_rule_results (
            run_id TEXT NOT NULL, dataset_id TEXT NOT NULL, shortlist_rank INTEGER NOT NULL,
            pattern_id TEXT NOT NULL, exact_rule_id TEXT, status TEXT NOT NULL, status_reason TEXT NOT NULL,
            dev_count_x INTEGER, dev_count_x_pos INTEGER, dev_confidence REAL, dev_lift REAL,
            test_n INTEGER NOT NULL, test_positives INTEGER NOT NULL, test_count_x INTEGER,
            test_count_x_pos INTEGER, test_coverage REAL, test_support REAL, test_confidence REAL,
            test_lift REAL, test_largest_group_frac REAL, test_undefined_reason TEXT NOT NULL,
            PRIMARY KEY (run_id, dataset_id, shortlist_rank)
        );
        INSERT INTO final_rule_results VALUES (
            'phase11-final-test', 'kc1', 1, 'ev(g)=HIGH & loc=HIGH => defects=1', 'exact#1',
            'evaluated', 'ok', 216, 81, 0.375, 2.42, 422, 65, 45, 15, 0.1066, 0.0355,
            0.333333, 2.1641, 0.0889, ''
        );

        CREATE TABLE final_effort_summary (
            run_id TEXT NOT NULL, dataset_id TEXT NOT NULL, policy TEXT NOT NULL,
            eligible_modules INTEGER NOT NULL, excluded_nonpositive_loc INTEGER NOT NULL,
            eligible_loc REAL NOT NULL, budget_loc REAL NOT NULL, eligible_defective_modules INTEGER NOT NULL,
            modules_reviewed INTEGER NOT NULL, spent_loc REAL NOT NULL, found_defective_modules REAL NOT NULL,
            recall_at_20pct_loc REAL, PRIMARY KEY (run_id, dataset_id, policy)
        );
        INSERT INTO final_effort_summary VALUES (
            'phase11-final-test', 'kc1', 'rf_score_per_loc', 422, 0, 1000.0, 200.0, 65, 101, 198.0, 28.0, 0.430769
        );

        CREATE TABLE final_effort_curves (
            run_id TEXT NOT NULL, dataset_id TEXT NOT NULL, policy TEXT NOT NULL,
            loc_fraction REAL NOT NULL, recall REAL,
            PRIMARY KEY (run_id, dataset_id, policy, loc_fraction)
        );
        INSERT INTO final_effort_curves VALUES ('phase11-final-test', 'kc1', 'rf_score_per_loc', 0.2, 0.430769);

        CREATE TABLE final_bootstrap_summary (
            run_id TEXT NOT NULL, dataset_id TEXT NOT NULL, metric_name TEXT NOT NULL,
            point_estimate REAL, ci_low_95 REAL, ci_high_95 REAL,
            attempted_draws INTEGER NOT NULL, valid_draws INTEGER NOT NULL, invalid_reasons TEXT NOT NULL,
            PRIMARY KEY (run_id, dataset_id, metric_name)
        );
        INSERT INTO final_bootstrap_summary VALUES (
            'phase11-final-test', 'kc1', 'selected_minus_dummy_ap', 0.317153, 0.1849, 0.4550, 1000, 1000, ''
        );
        """
    )
    conn.commit()
    conn.close()


def test_final_research_endpoint_503_and_200(tmp_path: Path) -> None:
    missing_db = tmp_path / "missing_final.sqlite3"
    app.dependency_overrides[get_final_db_path] = lambda: missing_db
    try:
        client = TestClient(app)
        resp_503 = client.get("/api/v1/research/final/summary?dataset_id=kc1")
        assert resp_503.status_code == 503
        assert resp_503.json()["detail"]["error"] == "final_research_store_unavailable"

        final_db = tmp_path / "final_test_warehouse.sqlite3"
        _seed_final_test_warehouse(final_db)
        app.dependency_overrides[get_final_db_path] = lambda: final_db

        resp_200 = client.get("/api/v1/research/final/summary?dataset_id=kc1")
        assert resp_200.status_code == 200
        payload = resp_200.json()
        assert payload["schema_version"] == EXPECTED_FINAL_SCHEMA_VERSION
        assert payload["evidence_scope"] == "final_holdout"
        assert payload["dataset_id"] == "kc1"
        assert payload["models"][0]["model_id"] == "M5_RandomForest"
        assert payload["effort_summaries"][0]["recall_at_20pct_loc"] == 0.430769
        assert payload["bootstrap"][0]["valid_draws"] == 1000

        assert client.get("/api/v1/research/final/summary?dataset_id=invalid").status_code == 400
    finally:
        app.dependency_overrides.clear()
