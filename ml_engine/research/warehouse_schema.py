"""Versioned SQLite analytical warehouse DDL and OLAP views for Phase 09."""

from __future__ import annotations

WAREHOUSE_SCHEMA_VERSION = "research-warehouse-v1.1"

WAREHOUSE_DDL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS schema_metadata (
    schema_version TEXT PRIMARY KEY,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS dim_collections (
    collection_id TEXT PRIMARY KEY,
    collection_version TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status = 'completed'),
    evidence_scope TEXT NOT NULL CHECK (evidence_scope = 'development_only'),
    holdout_excluded INTEGER NOT NULL CHECK (holdout_excluded = 1),
    has_clustering INTEGER NOT NULL CHECK (has_clustering IN (0, 1)),
    manifest_sha256 TEXT NOT NULL,
    expected_counts_json TEXT NOT NULL,
    logical_content_sha256 TEXT NOT NULL,
    created_at TEXT NOT NULL,
    description TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS dim_component_runs (
    collection_id TEXT NOT NULL,
    stage TEXT NOT NULL CHECK (stage IN ('phase05', 'phase06', 'phase07', 'phase08')),
    run_id TEXT NOT NULL,
    manifest_filename TEXT NOT NULL,
    manifest_sha256 TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status = 'completed'),
    code_revision TEXT NOT NULL,
    source_digest TEXT,
    supersedes_run_id TEXT,
    source_oof_run_id TEXT,
    reused_shap_from_run_id TEXT,
    config_sha256 TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (collection_id, stage),
    UNIQUE (collection_id, run_id),
    FOREIGN KEY (collection_id) REFERENCES dim_collections(collection_id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS dim_artifact_digests (
    collection_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    run_id TEXT NOT NULL,
    relative_path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    byte_size INTEGER NOT NULL CHECK (byte_size >= 0),
    PRIMARY KEY (collection_id, stage, relative_path),
    FOREIGN KEY (collection_id, stage) REFERENCES dim_component_runs(collection_id, stage) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS dim_datasets (
    collection_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    dataset_name TEXT NOT NULL,
    openml_id INTEGER NOT NULL,
    dataset_version INTEGER NOT NULL,
    raw_sha256 TEXT NOT NULL,
    raw_row_count INTEGER NOT NULL CHECK (raw_row_count >= 0),
    valid_row_count INTEGER NOT NULL CHECK (valid_row_count >= 0),
    dev_row_count INTEGER NOT NULL CHECK (dev_row_count >= 0),
    dev_positive_count INTEGER NOT NULL CHECK (dev_positive_count >= 0),
    dev_group_count INTEGER NOT NULL CHECK (dev_group_count >= 0),
    holdout_locked_row_count INTEGER NOT NULL CHECK (holdout_locked_row_count >= 0),
    partition_manifest_git_sha256 TEXT,
    partition_manifest_disk_sha256 TEXT NOT NULL,
    protocol_sha256 TEXT NOT NULL,
    audit_missing_cells INTEGER CHECK (audit_missing_cells IS NULL OR audit_missing_cells >= 0),
    audit_repeated_group_rows INTEGER CHECK (audit_repeated_group_rows IS NULL OR audit_repeated_group_rows >= 0),
    audit_conflicting_groups INTEGER CHECK (audit_conflicting_groups IS NULL OR audit_conflicting_groups >= 0),
    audit_availability_reason TEXT,
    PRIMARY KEY (collection_id, dataset_id),
    FOREIGN KEY (collection_id) REFERENCES dim_collections(collection_id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS dim_protocols (
    collection_id TEXT NOT NULL,
    protocol_id TEXT NOT NULL,
    protocol_sha256 TEXT NOT NULL,
    is_primary INTEGER NOT NULL CHECK (is_primary IN (0, 1)),
    description TEXT NOT NULL,
    PRIMARY KEY (collection_id, protocol_id),
    FOREIGN KEY (collection_id) REFERENCES dim_collections(collection_id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS dim_dev_observations (
    collection_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    row_id TEXT NOT NULL,
    group_id TEXT NOT NULL,
    partition_name TEXT NOT NULL CHECK (partition_name = 'development'),
    group_cv_fold INTEGER NOT NULL CHECK (group_cv_fold >= 0),
    conventional_cv_fold INTEGER NOT NULL CHECK (conventional_cv_fold >= 0),
    target INTEGER NOT NULL CHECK (target IN (0, 1)),
    loc REAL NOT NULL,
    PRIMARY KEY (collection_id, dataset_id, row_id),
    FOREIGN KEY (collection_id, dataset_id) REFERENCES dim_datasets(collection_id, dataset_id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS dim_models (
    collection_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    display_name TEXT NOT NULL,
    score_type TEXT NOT NULL,
    requires_scaling INTEGER NOT NULL CHECK (requires_scaling IN (0, 1)),
    config_json TEXT NOT NULL,
    PRIMARY KEY (collection_id, model_id),
    FOREIGN KEY (collection_id) REFERENCES dim_collections(collection_id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS dim_policies (
    collection_id TEXT NOT NULL,
    policy_id TEXT NOT NULL,
    display_name TEXT NOT NULL,
    budget_fraction REAL NOT NULL CHECK (budget_fraction > 0.0 AND budget_fraction <= 1.0),
    tie_breaker TEXT NOT NULL,
    PRIMARY KEY (collection_id, policy_id),
    FOREIGN KEY (collection_id) REFERENCES dim_collections(collection_id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS fact_oof_predictions (
    collection_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    protocol_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    row_id TEXT NOT NULL,
    fold INTEGER NOT NULL CHECK (fold >= 0),
    group_id TEXT NOT NULL,
    true_target INTEGER NOT NULL CHECK (true_target IN (0, 1)),
    pred_target INTEGER NOT NULL CHECK (pred_target IN (0, 1)),
    positive_score REAL NOT NULL,
    score_type TEXT NOT NULL,
    train_group_overlap INTEGER NOT NULL CHECK (train_group_overlap IN (0, 1)),
    PRIMARY KEY (collection_id, run_id, dataset_id, protocol_id, model_id, row_id),
    FOREIGN KEY (collection_id, dataset_id, row_id) REFERENCES dim_dev_observations(collection_id, dataset_id, row_id) ON DELETE RESTRICT,
    FOREIGN KEY (collection_id, protocol_id) REFERENCES dim_protocols(collection_id, protocol_id) ON DELETE RESTRICT,
    FOREIGN KEY (collection_id, model_id) REFERENCES dim_models(collection_id, model_id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS fact_model_fold_metrics (
    collection_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    protocol_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    fold INTEGER NOT NULL CHECK (fold >= 0),
    train_obs INTEGER NOT NULL,
    val_obs INTEGER NOT NULL,
    train_groups INTEGER NOT NULL,
    val_groups INTEGER NOT NULL,
    shared_groups INTEGER NOT NULL,
    train_positives INTEGER NOT NULL,
    val_positives INTEGER NOT NULL,
    feature_count_after_prep INTEGER NOT NULL,
    fit_time_s REAL NOT NULL,
    pred_time_s REAL NOT NULL,
    n_samples INTEGER NOT NULL,
    positive_count INTEGER NOT NULL,
    negative_count INTEGER NOT NULL,
    positive_prevalence REAL NOT NULL,
    tp INTEGER NOT NULL,
    fp INTEGER NOT NULL,
    tn INTEGER NOT NULL,
    fn INTEGER NOT NULL,
    average_precision REAL NOT NULL,
    roc_auc REAL,
    accuracy REAL NOT NULL,
    balanced_accuracy REAL NOT NULL,
    precision REAL NOT NULL,
    recall REAL NOT NULL,
    f1 REAL NOT NULL,
    mcc REAL NOT NULL,
    PRIMARY KEY (collection_id, run_id, dataset_id, protocol_id, model_id, fold),
    FOREIGN KEY (collection_id, dataset_id) REFERENCES dim_datasets(collection_id, dataset_id) ON DELETE RESTRICT,
    FOREIGN KEY (collection_id, protocol_id) REFERENCES dim_protocols(collection_id, protocol_id) ON DELETE RESTRICT,
    FOREIGN KEY (collection_id, model_id) REFERENCES dim_models(collection_id, model_id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS fact_model_summaries (
    collection_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    protocol_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    display_name TEXT NOT NULL,
    score_type TEXT NOT NULL,
    positive_prevalence REAL NOT NULL,
    n_folds INTEGER NOT NULL,
    total_val_samples INTEGER NOT NULL,
    total_positives INTEGER NOT NULL,
    total_tp INTEGER NOT NULL,
    total_fp INTEGER NOT NULL,
    total_tn INTEGER NOT NULL,
    total_fn INTEGER NOT NULL,
    mean_fit_time_s REAL NOT NULL,
    mean_pred_time_s REAL NOT NULL,
    total_fit_time_s REAL NOT NULL,
    total_pred_time_s REAL NOT NULL,
    average_precision_mean REAL NOT NULL,
    average_precision_std REAL NOT NULL,
    roc_auc_mean REAL,
    roc_auc_std REAL,
    accuracy_mean REAL NOT NULL,
    accuracy_std REAL NOT NULL,
    balanced_accuracy_mean REAL NOT NULL,
    balanced_accuracy_std REAL NOT NULL,
    precision_mean REAL NOT NULL,
    precision_std REAL NOT NULL,
    recall_mean REAL NOT NULL,
    recall_std REAL NOT NULL,
    f1_mean REAL NOT NULL,
    f1_std REAL NOT NULL,
    mcc_mean REAL NOT NULL,
    mcc_std REAL NOT NULL,
    pooled_average_precision REAL NOT NULL,
    pooled_roc_auc REAL,
    pooled_f1 REAL NOT NULL,
    pooled_precision REAL NOT NULL,
    pooled_recall REAL NOT NULL,
    pooled_mcc REAL NOT NULL,
    rank_by_mean_ap INTEGER NOT NULL,
    PRIMARY KEY (collection_id, run_id, dataset_id, protocol_id, model_id),
    FOREIGN KEY (collection_id, dataset_id) REFERENCES dim_datasets(collection_id, dataset_id) ON DELETE RESTRICT,
    FOREIGN KEY (collection_id, protocol_id) REFERENCES dim_protocols(collection_id, protocol_id) ON DELETE RESTRICT,
    FOREIGN KEY (collection_id, model_id) REFERENCES dim_models(collection_id, model_id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS fact_protocol_comparison (
    collection_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    display_name TEXT NOT NULL,
    group_average_precision_mean REAL NOT NULL,
    conv_average_precision_mean REAL NOT NULL,
    delta_average_precision REAL NOT NULL,
    delta_average_precision_pp REAL NOT NULL,
    group_roc_auc_mean REAL,
    conv_roc_auc_mean REAL,
    delta_roc_auc REAL,
    delta_roc_auc_pp REAL,
    group_f1_mean REAL NOT NULL,
    conv_f1_mean REAL NOT NULL,
    delta_f1 REAL NOT NULL,
    delta_f1_pp REAL NOT NULL,
    group_precision_mean REAL NOT NULL,
    conv_precision_mean REAL NOT NULL,
    delta_precision REAL NOT NULL,
    delta_precision_pp REAL NOT NULL,
    group_recall_mean REAL NOT NULL,
    conv_recall_mean REAL NOT NULL,
    delta_recall REAL NOT NULL,
    delta_recall_pp REAL NOT NULL,
    group_balanced_accuracy_mean REAL NOT NULL,
    conv_balanced_accuracy_mean REAL NOT NULL,
    delta_balanced_accuracy REAL NOT NULL,
    delta_balanced_accuracy_pp REAL NOT NULL,
    group_mcc_mean REAL NOT NULL,
    conv_mcc_mean REAL NOT NULL,
    delta_mcc REAL NOT NULL,
    delta_mcc_pp REAL NOT NULL,
    PRIMARY KEY (collection_id, run_id, dataset_id, model_id),
    FOREIGN KEY (collection_id, dataset_id) REFERENCES dim_datasets(collection_id, dataset_id) ON DELETE RESTRICT,
    FOREIGN KEY (collection_id, model_id) REFERENCES dim_models(collection_id, model_id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS fact_leakage_subgroups (
    collection_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    display_name TEXT NOT NULL,
    subgroup TEXT NOT NULL,
    n_samples INTEGER NOT NULL,
    positive_count INTEGER NOT NULL,
    negative_count INTEGER NOT NULL,
    positive_prevalence REAL NOT NULL,
    tp INTEGER NOT NULL,
    fp INTEGER NOT NULL,
    tn INTEGER NOT NULL,
    fn INTEGER NOT NULL,
    average_precision REAL NOT NULL,
    roc_auc REAL,
    accuracy REAL NOT NULL,
    balanced_accuracy REAL NOT NULL,
    precision REAL NOT NULL,
    recall REAL NOT NULL,
    f1 REAL NOT NULL,
    mcc REAL NOT NULL,
    PRIMARY KEY (collection_id, run_id, dataset_id, model_id, subgroup),
    FOREIGN KEY (collection_id, dataset_id) REFERENCES dim_datasets(collection_id, dataset_id) ON DELETE RESTRICT,
    FOREIGN KEY (collection_id, model_id) REFERENCES dim_models(collection_id, model_id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS fact_classification_curves (
    collection_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    protocol_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    curve_type TEXT NOT NULL CHECK (curve_type IN ('pr', 'roc')),
    point_index INTEGER NOT NULL CHECK (point_index >= 0),
    x_val REAL NOT NULL,
    y_val REAL NOT NULL,
    PRIMARY KEY (collection_id, run_id, dataset_id, protocol_id, model_id, curve_type, point_index),
    FOREIGN KEY (collection_id, dataset_id) REFERENCES dim_datasets(collection_id, dataset_id) ON DELETE RESTRICT,
    FOREIGN KEY (collection_id, protocol_id) REFERENCES dim_protocols(collection_id, protocol_id) ON DELETE RESTRICT,
    FOREIGN KEY (collection_id, model_id) REFERENCES dim_models(collection_id, model_id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS fact_rule_bins (
    collection_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    fold INTEGER NOT NULL CHECK (fold >= 0),
    feature_name TEXT NOT NULL,
    mode TEXT NOT NULL,
    cut_points TEXT NOT NULL,
    intervals TEXT NOT NULL,
    train_min REAL NOT NULL,
    train_max REAL NOT NULL,
    PRIMARY KEY (collection_id, run_id, dataset_id, fold, feature_name),
    FOREIGN KEY (collection_id, dataset_id) REFERENCES dim_datasets(collection_id, dataset_id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS fact_itemset_parity (
    collection_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    fold INTEGER NOT NULL CHECK (fold >= 0),
    n_train INTEGER NOT NULL,
    effective_min_count INTEGER NOT NULL,
    apriori_itemsets INTEGER NOT NULL,
    fpgrowth_itemsets INTEGER NOT NULL,
    exhaustive_itemsets INTEGER NOT NULL,
    exact_parity INTEGER NOT NULL CHECK (exact_parity IN (0, 1)),
    PRIMARY KEY (collection_id, run_id, dataset_id, fold),
    FOREIGN KEY (collection_id, dataset_id) REFERENCES dim_datasets(collection_id, dataset_id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS fact_rule_runtime (
    collection_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    fold INTEGER NOT NULL CHECK (fold >= 0),
    n_train INTEGER NOT NULL,
    encoding_time_s REAL NOT NULL,
    apriori_median_s REAL NOT NULL,
    apriori_iqr_s REAL NOT NULL,
    fpgrowth_median_s REAL NOT NULL,
    fpgrowth_iqr_s REAL NOT NULL,
    PRIMARY KEY (collection_id, run_id, dataset_id, fold),
    FOREIGN KEY (collection_id, dataset_id) REFERENCES dim_datasets(collection_id, dataset_id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS fact_rules_fold_evaluation (
    collection_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    fold INTEGER NOT NULL CHECK (fold >= 0),
    pattern_id TEXT NOT NULL,
    exact_rule_id TEXT NOT NULL,
    antecedent_size INTEGER NOT NULL,
    is_redundant INTEGER NOT NULL CHECK (is_redundant IN (0, 1)),
    train_n INTEGER NOT NULL,
    train_positives INTEGER NOT NULL,
    train_count_x INTEGER NOT NULL,
    train_count_x_pos INTEGER NOT NULL,
    train_coverage REAL NOT NULL,
    train_support REAL NOT NULL,
    train_confidence REAL NOT NULL,
    train_lift REAL NOT NULL,
    train_conf_gain REAL NOT NULL,
    train_covered_groups INTEGER NOT NULL,
    train_largest_group_frac REAL NOT NULL,
    val_n INTEGER NOT NULL,
    val_positives INTEGER NOT NULL,
    val_count_x INTEGER NOT NULL,
    val_count_x_pos INTEGER NOT NULL,
    val_coverage REAL NOT NULL,
    val_support REAL NOT NULL,
    val_confidence REAL,
    val_lift REAL,
    val_conf_gain REAL,
    val_covered_groups INTEGER NOT NULL,
    val_largest_group_frac REAL,
    val_undefined_reason TEXT,
    PRIMARY KEY (collection_id, run_id, dataset_id, fold, exact_rule_id),
    FOREIGN KEY (collection_id, dataset_id) REFERENCES dim_datasets(collection_id, dataset_id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS fact_rule_stability (
    collection_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    pattern_id TEXT NOT NULL,
    antecedent_size INTEGER NOT NULL,
    training_fold_count INTEGER NOT NULL,
    evaluable_val_folds INTEGER NOT NULL,
    non_redundant_folds INTEGER NOT NULL,
    distinct_exact_rules INTEGER NOT NULL,
    median_train_lift REAL NOT NULL,
    median_val_confidence REAL,
    median_val_lift REAL,
    iqr_val_lift REAL,
    median_val_coverage REAL NOT NULL,
    frac_evaluable_lift_gt1 REAL,
    total_val_matches INTEGER NOT NULL,
    total_val_pos_matches INTEGER NOT NULL,
    PRIMARY KEY (collection_id, run_id, dataset_id, pattern_id),
    FOREIGN KEY (collection_id, dataset_id) REFERENCES dim_datasets(collection_id, dataset_id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS fact_rule_shortlist (
    collection_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    shortlist_rank INTEGER NOT NULL CHECK (shortlist_rank >= 1),
    pattern_id TEXT NOT NULL,
    record_json TEXT NOT NULL,
    PRIMARY KEY (collection_id, run_id, dataset_id, shortlist_rank),
    FOREIGN KEY (collection_id, run_id, dataset_id, pattern_id) REFERENCES fact_rule_stability(collection_id, run_id, dataset_id, pattern_id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS fact_effort_fold_results (
    collection_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    fold INTEGER NOT NULL CHECK (fold >= 0),
    policy TEXT NOT NULL,
    eligible_modules INTEGER NOT NULL,
    eligible_loc REAL NOT NULL,
    budget_loc REAL NOT NULL,
    eligible_defective_modules INTEGER NOT NULL,
    modules_reviewed REAL NOT NULL,
    spent_loc REAL NOT NULL,
    spent_loc_pct REAL NOT NULL,
    found_defective_modules REAL NOT NULL,
    recall_at_20pct_loc REAL,
    PRIMARY KEY (collection_id, run_id, dataset_id, fold, policy),
    FOREIGN KEY (collection_id, dataset_id) REFERENCES dim_datasets(collection_id, dataset_id) ON DELETE RESTRICT,
    FOREIGN KEY (collection_id, policy) REFERENCES dim_policies(collection_id, policy_id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS fact_effort_summaries (
    collection_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    policy TEXT NOT NULL,
    fold_recall_mean REAL,
    fold_recall_std REAL NOT NULL,
    pooled_recall_at_20pct_loc REAL,
    pooled_modules_reviewed REAL NOT NULL,
    pooled_eligible_modules INTEGER NOT NULL,
    pooled_spent_loc REAL NOT NULL,
    pooled_eligible_loc REAL NOT NULL,
    pooled_found_defective REAL NOT NULL,
    pooled_eligible_defective INTEGER NOT NULL,
    PRIMARY KEY (collection_id, run_id, dataset_id, policy),
    FOREIGN KEY (collection_id, dataset_id) REFERENCES dim_datasets(collection_id, dataset_id) ON DELETE RESTRICT,
    FOREIGN KEY (collection_id, policy) REFERENCES dim_policies(collection_id, policy_id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS fact_effort_curves (
    collection_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    policy TEXT NOT NULL,
    loc_fraction REAL NOT NULL,
    mean_recall REAL,
    std_recall REAL,
    null_reason TEXT,
    PRIMARY KEY (collection_id, run_id, dataset_id, policy, loc_fraction),
    FOREIGN KEY (collection_id, dataset_id) REFERENCES dim_datasets(collection_id, dataset_id) ON DELETE RESTRICT,
    FOREIGN KEY (collection_id, policy) REFERENCES dim_policies(collection_id, policy_id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS fact_random_fold_curve_details (
    collection_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    fold INTEGER NOT NULL CHECK (fold >= 0),
    loc_fraction REAL NOT NULL,
    n_permutations INTEGER NOT NULL,
    eligible_defective_modules INTEGER NOT NULL,
    perm_found_sum INTEGER NOT NULL,
    fold_mean_recall REAL,
    empirical_min_recall REAL,
    empirical_max_recall REAL,
    PRIMARY KEY (collection_id, run_id, dataset_id, fold, loc_fraction),
    FOREIGN KEY (collection_id, dataset_id) REFERENCES dim_datasets(collection_id, dataset_id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS fact_shap_fold_importance (
    collection_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    fold INTEGER NOT NULL CHECK (fold >= 0),
    feature_name TEXT NOT NULL,
    mean_abs_shap REAL NOT NULL,
    PRIMARY KEY (collection_id, run_id, dataset_id, fold, feature_name),
    FOREIGN KEY (collection_id, dataset_id) REFERENCES dim_datasets(collection_id, dataset_id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS fact_shap_global_importance (
    collection_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    feature_name TEXT NOT NULL,
    folds_present INTEGER NOT NULL,
    mean_abs_shap REAL NOT NULL,
    std_abs_shap REAL NOT NULL,
    rank INTEGER NOT NULL,
    PRIMARY KEY (collection_id, run_id, dataset_id, feature_name),
    FOREIGN KEY (collection_id, dataset_id) REFERENCES dim_datasets(collection_id, dataset_id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS fact_shap_local_examples (
    collection_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    example_role TEXT NOT NULL CHECK (example_role IN ('true_positive', 'false_positive', 'false_negative')),
    row_id TEXT NOT NULL,
    group_id TEXT NOT NULL,
    fold INTEGER NOT NULL,
    true_target INTEGER NOT NULL CHECK (true_target IN (0, 1)),
    pred_target INTEGER NOT NULL CHECK (pred_target IN (0, 1)),
    rf_score REAL NOT NULL,
    loc REAL NOT NULL,
    base_value REAL NOT NULL,
    shap_sum REAL NOT NULL,
    top_feature TEXT NOT NULL,
    top_feature_shap REAL NOT NULL,
    shap_vector_json TEXT NOT NULL,
    PRIMARY KEY (collection_id, run_id, dataset_id, example_role),
    FOREIGN KEY (collection_id, dataset_id, row_id) REFERENCES dim_dev_observations(collection_id, dataset_id, row_id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS fact_kmeans_per_fit (
    collection_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    k INTEGER NOT NULL,
    seed INTEGER NOT NULL,
    inertia REAL NOT NULL,
    n_unique_clusters INTEGER NOT NULL,
    collapsed INTEGER NOT NULL CHECK (collapsed IN (0, 1)),
    smallest_cluster_count INTEGER NOT NULL,
    smallest_cluster_fraction REAL NOT NULL,
    cluster_sizes_json TEXT NOT NULL,
    silhouette REAL,
    silhouette_null_reason TEXT,
    mean_ari_with_other_seeds REAL NOT NULL,
    PRIMARY KEY (collection_id, run_id, dataset_id, k, seed),
    FOREIGN KEY (collection_id, dataset_id) REFERENCES dim_datasets(collection_id, dataset_id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS fact_kmeans_by_k (
    collection_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    k INTEGER NOT NULL,
    all_seeds_valid INTEGER NOT NULL CHECK (all_seeds_valid IN (0, 1)),
    valid_silhouette_count INTEGER NOT NULL,
    collapsed_seed_count INTEGER NOT NULL,
    mean_silhouette REAL,
    std_silhouette REAL NOT NULL,
    mean_pairwise_ari REAL NOT NULL,
    min_pairwise_ari REAL NOT NULL,
    max_pairwise_ari REAL NOT NULL,
    mean_inertia REAL NOT NULL,
    min_smallest_cluster_fraction REAL NOT NULL,
    PRIMARY KEY (collection_id, run_id, dataset_id, k),
    FOREIGN KEY (collection_id, dataset_id) REFERENCES dim_datasets(collection_id, dataset_id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS fact_dbscan_grid (
    collection_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    min_samples INTEGER NOT NULL,
    eps_percentile INTEGER NOT NULL,
    eps REAL NOT NULL,
    n_clusters_excl_noise INTEGER NOT NULL,
    noise_count INTEGER NOT NULL,
    noise_fraction REAL NOT NULL,
    non_noise_count INTEGER NOT NULL,
    non_noise_coverage REAL NOT NULL,
    largest_cluster_count INTEGER NOT NULL,
    smallest_cluster_count INTEGER NOT NULL,
    cluster_sizes_json TEXT NOT NULL,
    non_noise_silhouette REAL,
    silhouette_null_reason TEXT,
    meets_coverage_threshold INTEGER NOT NULL CHECK (meets_coverage_threshold IN (0, 1)),
    PRIMARY KEY (collection_id, run_id, dataset_id, min_samples, eps_percentile),
    FOREIGN KEY (collection_id, dataset_id) REFERENCES dim_datasets(collection_id, dataset_id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS fact_cluster_memberships (
    collection_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    row_id TEXT NOT NULL,
    kmeans_k INTEGER,
    kmeans_seed INTEGER,
    kmeans_cluster INTEGER NOT NULL,
    dbscan_is_qualified_main INTEGER NOT NULL CHECK (dbscan_is_qualified_main IN (0, 1)),
    dbscan_cluster INTEGER NOT NULL,
    PRIMARY KEY (collection_id, run_id, dataset_id, row_id),
    FOREIGN KEY (collection_id, dataset_id, row_id) REFERENCES dim_dev_observations(collection_id, dataset_id, row_id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS fact_cluster_pca_coords (
    collection_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    row_id TEXT NOT NULL,
    pc1 REAL NOT NULL,
    pc2 REAL NOT NULL,
    kmeans_cluster INTEGER NOT NULL,
    dbscan_cluster INTEGER NOT NULL,
    PRIMARY KEY (collection_id, run_id, dataset_id, row_id),
    FOREIGN KEY (collection_id, dataset_id, row_id) REFERENCES dim_dev_observations(collection_id, dataset_id, row_id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS fact_cluster_profiles (
    collection_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    algorithm TEXT NOT NULL CHECK (algorithm IN ('kmeans', 'dbscan')),
    method TEXT NOT NULL,
    cluster_id INTEGER NOT NULL,
    is_noise INTEGER NOT NULL CHECK (is_noise IN (0, 1)),
    row_count INTEGER NOT NULL,
    fraction_of_dev REAL NOT NULL,
    distinct_predictor_groups INTEGER NOT NULL,
    largest_group_id TEXT NOT NULL,
    largest_group_rows INTEGER NOT NULL,
    largest_group_share REAL NOT NULL,
    defective_count INTEGER NOT NULL,
    non_defective_count INTEGER NOT NULL,
    defect_prevalence REAL NOT NULL,
    project_baseline_prevalence REAL NOT NULL,
    prevalence_ratio_vs_baseline REAL NOT NULL,
    medians_json TEXT NOT NULL,
    PRIMARY KEY (collection_id, run_id, dataset_id, algorithm, method, cluster_id),
    FOREIGN KEY (collection_id, dataset_id) REFERENCES dim_datasets(collection_id, dataset_id) ON DELETE RESTRICT
);

CREATE INDEX IF NOT EXISTS idx_oof_lookup ON fact_oof_predictions(collection_id, dataset_id, protocol_id, model_id, fold);
CREATE INDEX IF NOT EXISTS idx_fold_metrics_lookup ON fact_model_fold_metrics(collection_id, dataset_id, protocol_id, model_id);
CREATE INDEX IF NOT EXISTS idx_rules_eval_lookup ON fact_rules_fold_evaluation(collection_id, dataset_id, pattern_id, fold);
CREATE INDEX IF NOT EXISTS idx_effort_curve_lookup ON fact_effort_curves(collection_id, dataset_id, policy, loc_fraction);
CREATE INDEX IF NOT EXISTS idx_cluster_mem_lookup ON fact_cluster_memberships(collection_id, dataset_id, kmeans_cluster, dbscan_cluster);

CREATE VIEW IF NOT EXISTS vw_model_comparison_rollup AS
SELECT
    f.collection_id,
    f.run_id,
    f.dataset_id,
    f.protocol_id,
    f.model_id,
    s.display_name,
    s.score_type,
    COUNT(*) AS n_folds,
    SUM(f.tp) AS sum_tp,
    SUM(f.fp) AS sum_fp,
    SUM(f.tn) AS sum_tn,
    SUM(f.fn) AS sum_fn,
    CAST(SUM(f.tp) AS REAL) / NULLIF(SUM(f.tp) + SUM(f.fp), 0) AS recomputed_pooled_precision,
    CAST(SUM(f.tp) AS REAL) / NULLIF(SUM(f.tp) + SUM(f.fn), 0) AS recomputed_pooled_recall,
    s.average_precision_mean AS fold_ap_mean,
    s.average_precision_std AS fold_ap_std,
    s.pooled_average_precision,
    s.pooled_f1,
    s.rank_by_mean_ap
FROM fact_model_fold_metrics f
JOIN fact_model_summaries s
  ON f.collection_id = s.collection_id
 AND f.run_id = s.run_id
 AND f.dataset_id = s.dataset_id
 AND f.protocol_id = s.protocol_id
 AND f.model_id = s.model_id
GROUP BY f.collection_id, f.run_id, f.dataset_id, f.protocol_id, f.model_id;

CREATE VIEW IF NOT EXISTS vw_protocol_rq5_slice AS
SELECT
    collection_id,
    run_id,
    dataset_id,
    model_id,
    display_name,
    group_average_precision_mean,
    conv_average_precision_mean,
    delta_average_precision,
    delta_average_precision_pp,
    group_f1_mean,
    conv_f1_mean,
    delta_f1_pp
FROM fact_protocol_comparison;

CREATE VIEW IF NOT EXISTS vw_rule_stability_rollup AS
SELECT
    st.collection_id,
    st.run_id,
    st.dataset_id,
    st.pattern_id,
    st.antecedent_size,
    st.training_fold_count,
    st.evaluable_val_folds,
    st.non_redundant_folds,
    st.median_val_confidence,
    st.median_val_lift,
    SUM(ev.val_count_x) AS sum_val_matches,
    SUM(ev.val_count_x_pos) AS sum_val_pos_matches,
    CAST(SUM(ev.val_count_x_pos) AS REAL) / NULLIF(SUM(ev.val_count_x), 0) AS pooled_val_confidence
FROM fact_rule_stability st
JOIN fact_rules_fold_evaluation ev
  ON st.collection_id = ev.collection_id
 AND st.run_id = ev.run_id
 AND st.dataset_id = ev.dataset_id
 AND st.pattern_id = ev.pattern_id
GROUP BY st.collection_id, st.run_id, st.dataset_id, st.pattern_id;

CREATE VIEW IF NOT EXISTS vw_effort_20pct_rollup AS
SELECT
    es.collection_id,
    es.run_id,
    es.dataset_id,
    es.policy,
    es.fold_recall_mean,
    es.fold_recall_std,
    es.pooled_recall_at_20pct_loc,
    es.pooled_found_defective,
    es.pooled_eligible_defective,
    ec.mean_recall AS curve_mean_at_20pct,
    ec.std_recall AS curve_std_at_20pct
FROM fact_effort_summaries es
JOIN fact_effort_curves ec
  ON es.collection_id = ec.collection_id
 AND es.run_id = ec.run_id
 AND es.dataset_id = ec.dataset_id
 AND es.policy = ec.policy
WHERE ABS(ec.loc_fraction - 0.20) < 1e-9;

CREATE VIEW IF NOT EXISTS vw_cluster_profile_summary AS
SELECT
    collection_id,
    run_id,
    dataset_id,
    algorithm,
    method,
    cluster_id,
    is_noise,
    row_count,
    distinct_predictor_groups,
    largest_group_share,
    defective_count,
    defect_prevalence,
    project_baseline_prevalence,
    prevalence_ratio_vs_baseline
FROM fact_cluster_profiles;
"""
