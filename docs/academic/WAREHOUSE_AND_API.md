# Analytical SQLite Warehouse & Read-Only Research API (Phase 09)

**Schema Version:** `research-warehouse-v1.1`  
**Default Database Path (gitignored):** `research/warehouse/research_warehouse.sqlite3`  
**Collection ID:** `dev-v1` (Development-only; `final_holdout_LOCKED` excluded everywhere)  

## 1. Schema Diagram & Primary Keys (`34` Tables, `5` Views, `5` Indexes)

```mermaid
erDiagram
    dim_collections ||--o{ dim_component_runs : has
    dim_collections ||--o{ dim_datasets : scopes
    dim_collections ||--o{ dim_protocols : defines
    dim_collections ||--o{ dim_models : defines
    dim_collections ||--o{ dim_policies : defines
    dim_component_runs ||--o{ dim_artifact_digests : verifies
    dim_datasets ||--o{ dim_dev_observations : contains
    dim_dev_observations ||--o{ fact_oof_predictions : scored_by
    dim_dev_observations ||--o{ fact_shap_local_examples : explained_by
    dim_dev_observations ||--o{ fact_cluster_memberships : clustered_in
    dim_dev_observations ||--o{ fact_cluster_pca_coords : projected_to
    fact_rule_stability ||--o{ fact_rule_shortlist : ranks
```

- **Dimensions:** `dim_collections (collection_id)`, `dim_component_runs (collection_id, stage)`, `dim_artifact_digests (collection_id, stage, relative_path)`, `dim_datasets (collection_id, dataset_id)`, `dim_protocols (collection_id, protocol_id)`, `dim_dev_observations (collection_id, dataset_id, row_id)`, `dim_models (collection_id, model_id)`, `dim_policies (collection_id, policy_id)`.
- **Phase 05 Facts:** `fact_oof_predictions (collection_id, run_id, dataset_id, protocol_id, model_id, row_id)`, `fact_model_fold_metrics (..., fold)`, `fact_model_summaries (..., model_id)`, `fact_protocol_comparison (..., model_id)`, `fact_leakage_subgroups (..., subgroup)`, `fact_classification_curves (..., curve_type, point_index)`.
- **Phase 06 Facts:** `fact_rule_bins (..., fold, feature_name)`, `fact_itemset_parity (..., fold)`, `fact_rule_runtime (..., fold)`, `fact_rules_fold_evaluation (..., fold, exact_rule_id)`, `fact_rule_stability (..., pattern_id)`, `fact_rule_shortlist (..., shortlist_rank)`.
- **Phase 07 Facts:** `fact_effort_fold_results (..., fold, policy)`, `fact_effort_summaries (..., policy)`, `fact_effort_curves (..., policy, loc_fraction)`, `fact_random_fold_curve_details (..., fold, loc_fraction)`, `fact_shap_fold_importance (..., fold, feature_name)`, `fact_shap_global_importance (..., feature_name)`, `fact_shap_local_examples (..., example_role)`.
- **Phase 08 Facts (Optional):** `fact_kmeans_per_fit (..., k, seed)`, `fact_kmeans_by_k (..., k)`, `fact_dbscan_grid (..., min_samples, eps_percentile)`, `fact_cluster_memberships (..., row_id)`, `fact_cluster_pca_coords (..., row_id)`, `fact_cluster_profiles (..., algorithm, method, cluster_id)`.

## 2. OLAP Views (Roll-Up, Drill-Down, Slice & Dice)

- `vw_model_comparison_rollup`: Sums fold `tp`, `fp`, `tn`, `fn` to compute pooled precision/recall while preserving fold AP mean/SD separately.
- `vw_protocol_rq5_slice`: Slices `fact_protocol_comparison` by dataset and model.
- `vw_rule_stability_rollup`: Joins `fact_rule_stability` with summed validation match counts (`SUM(val_count_x_pos) / NULLIF(SUM(val_count_x), 0)`).
- `vw_effort_20pct_rollup`: Joins `fact_effort_summaries` with `fact_effort_curves` at `loc_fraction = 0.20`.
- `vw_cluster_profile_summary`: Descriptive cluster prevalence profiles including noise (`-1`).

## 3. CLI Commands

- **Ingest:** `python -m ml_engine.research warehouse ingest --collection-id dev-v1`
- **Verify:** `python -m ml_engine.research warehouse verify --collection-id dev-v1`
- **Rebuild in Fresh Safe Path:** `python -m ml_engine.research warehouse rebuild --collection-id dev-v1` (defaults to a fresh timestamped path; builds in a unique temp DB, verifies counts & logical content digest, and replaces `--db-path` only when `--replace` is passed and the existing DB passes identity verification)
- **Reconcile Source ↔ SQL ↔ API:** `python -m ml_engine.research warehouse reconcile --collection-id dev-v1`

## 4. Read-Only FastAPI Endpoints (`/api/v1/research/...`)

- `GET /api/v1/research/collections`
- `GET /api/v1/research/collections/{collection_id}/provenance`
- `GET /api/v1/research/collections/{collection_id}/models/comparison?dataset_id=kc1&protocol_id=group_cv`
- `GET /api/v1/research/collections/{collection_id}/models/folds?dataset_id=kc1&limit=100&offset=0`
- `GET /api/v1/research/collections/{collection_id}/models/curves?dataset_id=kc1&curve_type=pr`
- `GET /api/v1/research/collections/{collection_id}/models/oof?dataset_id=jm1&protocol_id=conventional_cv&model_id=M2_GaussianNB&fold=0&limit=500`
- `GET /api/v1/research/collections/{collection_id}/rules?dataset_id=kc1`
- `GET /api/v1/research/collections/{collection_id}/effort?dataset_id=kc1&loc_fraction=0.20`
- `GET /api/v1/research/collections/{collection_id}/explanations?dataset_id=kc1`
- `GET /api/v1/research/collections/{collection_id}/clusters?dataset_id=jm1` (supports optional paginated `include_pca=true` and `include_memberships=true`)

All queries use read-only SQLite URIs (`?mode=ro`, `PRAGMA query_only = ON`), parameterized bindings, allowlisted filters/sort fields, and deterministic `ORDER BY`. Missing or incompatible databases return HTTP `503` without creating any file.
