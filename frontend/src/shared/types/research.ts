export interface ComponentRunOut {
  stage: string;
  run_id: string;
  manifest_filename: string;
  manifest_sha256: string;
  status: string;
  code_revision: string;
  source_digest: string | null;
  supersedes_run_id: string | null;
  source_oof_run_id: string | null;
  reused_shap_from_run_id: string | null;
  config_sha256: string;
  created_at: string;
}

export interface CollectionSummaryOut {
  collection_id: string;
  collection_version: string;
  status: string;
  evidence_scope: string;
  holdout_excluded: boolean;
  has_clustering: boolean;
  manifest_sha256: string;
  created_at: string;
  description: string;
  component_runs: ComponentRunOut[];
}

export interface CollectionsListResponse {
  schema_version: string;
  collections: CollectionSummaryOut[];
}

export interface DatasetProvenanceOut {
  dataset_id: string;
  dataset_name: string;
  openml_id: number;
  dataset_version: number;
  raw_sha256: string;
  raw_row_count: number;
  valid_row_count: number;
  dev_row_count: number;
  dev_positive_count: number;
  dev_group_count: number;
  holdout_locked_row_count: number;
  partition_manifest_git_sha256: string | null;
  partition_manifest_disk_sha256: string;
  protocol_sha256: string;
  audit_missing_cells: number | null;
  audit_repeated_group_rows: number | null;
  audit_conflicting_groups: number | null;
  audit_availability_reason: string | null;
}

export interface ProtocolOut {
  protocol_id: string;
  protocol_sha256: string;
  is_primary: boolean;
  description: string;
}

export interface ArtifactDigestOut {
  stage: string;
  run_id: string;
  relative_path: string;
  sha256: string;
  byte_size: number;
}

export interface ProvenanceResponse {
  collection_id: string;
  evidence_scope: string;
  holdout_excluded: boolean;
  has_clustering: boolean;
  component_runs: ComponentRunOut[];
  datasets: DatasetProvenanceOut[];
  protocols: ProtocolOut[];
  artifact_digests: ArtifactDigestOut[];
}

export interface ModelSummaryRow {
  collection_id: string;
  run_id: string;
  dataset_id: string;
  protocol_id: string;
  model_id: string;
  display_name: string;
  score_type: string;
  positive_prevalence: number;
  n_folds: number;
  total_val_samples: number;
  total_positives: number;
  total_tp: number;
  total_fp: number;
  total_tn: number;
  total_fn: number;
  mean_fit_time_s: number;
  mean_pred_time_s: number;
  total_fit_time_s: number;
  total_pred_time_s: number;
  average_precision_mean: number;
  average_precision_std: number;
  roc_auc_mean: number | null;
  roc_auc_std: number | null;
  accuracy_mean: number;
  accuracy_std: number;
  balanced_accuracy_mean: number;
  balanced_accuracy_std: number;
  precision_mean: number;
  precision_std: number;
  recall_mean: number;
  recall_std: number;
  f1_mean: number;
  f1_std: number;
  mcc_mean: number;
  mcc_std: number;
  pooled_average_precision: number;
  pooled_roc_auc: number | null;
  pooled_f1: number;
  pooled_precision: number;
  pooled_recall: number;
  pooled_mcc: number;
  rank_by_mean_ap: number;
  sum_tp: number;
  sum_fp: number;
  sum_tn: number;
  sum_fn: number;
  recomputed_pooled_precision: number;
  recomputed_pooled_recall: number;
}

export interface ProtocolComparisonRq5Row {
  collection_id: string;
  run_id: string;
  dataset_id: string;
  model_id: string;
  display_name: string;
  group_average_precision_mean: number;
  conv_average_precision_mean: number;
  delta_average_precision: number;
  delta_average_precision_pp: number;
  group_roc_auc_mean: number | null;
  conv_roc_auc_mean: number | null;
  delta_roc_auc: number | null;
  delta_roc_auc_pp: number | null;
  group_f1_mean: number;
  conv_f1_mean: number;
  delta_f1: number;
  delta_f1_pp: number;
  group_precision_mean: number;
  conv_precision_mean: number;
  delta_precision: number;
  delta_precision_pp: number;
  group_recall_mean: number;
  conv_recall_mean: number;
  delta_recall: number;
  delta_recall_pp: number;
  group_balanced_accuracy_mean: number;
  conv_balanced_accuracy_mean: number;
  delta_balanced_accuracy: number;
  delta_balanced_accuracy_pp: number;
  group_mcc_mean: number;
  conv_mcc_mean: number;
  delta_mcc: number;
  delta_mcc_pp: number;
}

export interface ModelComparisonResponse {
  collection_id: string;
  evidence_scope: string;
  units: Record<string, string>;
  summaries: ModelSummaryRow[];
  protocol_comparison_rq5: ProtocolComparisonRq5Row[];
}

export interface ModelFoldRow {
  collection_id: string;
  run_id: string;
  dataset_id: string;
  protocol_id: string;
  model_id: string;
  fold: number;
  train_obs: number;
  val_obs: number;
  train_groups: number;
  val_groups: number;
  shared_groups: number;
  train_positives: number;
  val_positives: number;
  feature_count_after_prep: number;
  fit_time_s: number;
  pred_time_s: number;
  n_samples: number;
  positive_count: number;
  negative_count: number;
  positive_prevalence: number;
  tp: number;
  fp: number;
  tn: number;
  fn: number;
  average_precision: number;
  roc_auc: number | null;
  accuracy: number;
  balanced_accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  mcc: number;
}

export interface ModelFoldsResponse {
  collection_id: string;
  evidence_scope: string;
  total: number;
  limit: number;
  offset: number;
  folds: ModelFoldRow[];
}

export interface ClassificationCurvePoint {
  dataset_id: string;
  protocol_id: string;
  model_id: string;
  curve_type: string;
  point_index: number;
  x_val: number;
  y_val: number;
}

export interface ClassificationCurvesResponse {
  collection_id: string;
  evidence_scope: string;
  points: ClassificationCurvePoint[];
}

export interface OofPredictionRow {
  dataset_id: string;
  row_id: string;
  group_id: string;
  fold: number;
  model_id: string;
  protocol_id: string;
  true_target: number;
  pred_target: number;
  positive_score: number;
  score_type: string;
  train_group_overlap: number;
}

export interface OofPredictionsResponse {
  collection_id: string;
  evidence_scope: string;
  total: number;
  limit: number;
  offset: number;
  predictions: OofPredictionRow[];
}

export interface RuleShortlistRow {
  dataset_id: string;
  shortlist_rank: number;
  pattern_id: string;
  details: Record<string, unknown>;
}

export interface RuleStabilityRow {
  collection_id: string;
  run_id: string;
  dataset_id: string;
  pattern_id: string;
  antecedent_size: number;
  training_fold_count: number;
  evaluable_val_folds: number;
  non_redundant_folds: number;
  median_val_confidence: number | null;
  median_val_lift: number | null;
  sum_val_matches: number;
  sum_val_pos_matches: number;
  pooled_val_confidence: number | null;
}

export interface RuleItemsetParityRow {
  collection_id: string;
  run_id: string;
  dataset_id: string;
  fold: number;
  n_train: number;
  effective_min_count: number;
  apriori_itemsets: number;
  fpgrowth_itemsets: number;
  exhaustive_itemsets: number;
  exact_parity: boolean | number;
}

export interface RuleRuntimeRow {
  collection_id: string;
  run_id: string;
  dataset_id: string;
  fold: number;
  n_train: number;
  encoding_time_s: number;
  apriori_median_s: number;
  apriori_iqr_s: number;
  fpgrowth_median_s: number;
  fpgrowth_iqr_s: number;
}

export interface RuleFoldEvaluationRow {
  collection_id: string;
  run_id: string;
  dataset_id: string;
  fold: number;
  pattern_id: string;
  exact_rule_id: string;
  antecedent_size: number;
  is_redundant: boolean | number;
  train_n: number;
  train_positives: number;
  train_count_x: number;
  train_count_x_pos: number;
  train_coverage: number;
  train_support: number;
  train_confidence: number;
  train_lift: number;
  train_conf_gain: number;
  train_covered_groups: number;
  train_largest_group_frac: number;
  val_n: number;
  val_positives: number;
  val_count_x: number;
  val_count_x_pos: number;
  val_coverage: number | null;
  val_support: number | null;
  val_confidence: number | null;
  val_lift: number | null;
  val_conf_gain: number | null;
  val_covered_groups: number | null;
  val_largest_group_frac: number | null;
  val_undefined_reason: string | null;
}

export interface RulesResponse {
  collection_id: string;
  evidence_scope: string;
  shortlist: RuleShortlistRow[];
  stability: RuleStabilityRow[];
  itemset_parity: RuleItemsetParityRow[];
  runtime_summary: RuleRuntimeRow[];
  fold_evaluations_total: number;
  fold_evaluations_limit: number;
  fold_evaluations_offset: number;
  fold_evaluations: RuleFoldEvaluationRow[];
}

export interface EffortSummaryRow {
  collection_id: string;
  run_id: string;
  dataset_id: string;
  policy: string;
  fold_recall_mean: number;
  fold_recall_std: number;
  pooled_recall_at_20pct_loc: number;
  pooled_modules_reviewed: number;
  pooled_eligible_modules: number;
  pooled_spent_loc: number;
  pooled_eligible_loc: number;
  pooled_found_defective: number;
  pooled_eligible_defective: number;
}

export interface EffortFoldResultRow {
  collection_id: string;
  run_id: string;
  dataset_id: string;
  fold: number;
  policy: string;
  eligible_modules: number;
  eligible_loc: number;
  budget_loc: number;
  eligible_defective_modules: number;
  modules_reviewed: number;
  spent_loc: number;
  spent_loc_pct: number;
  found_defective_modules: number;
  recall_at_20pct_loc: number | null;
}

export interface EffortCurveRow {
  collection_id: string;
  run_id: string;
  dataset_id: string;
  policy: string;
  loc_fraction: number;
  mean_recall: number | null;
  std_recall: number | null;
  null_reason: string | null;
}

export interface RandomFoldDetailRow {
  collection_id: string;
  run_id: string;
  dataset_id: string;
  fold: number;
  loc_fraction: number;
  n_permutations: number;
  eligible_defective_modules: number;
  perm_found_sum: number;
  fold_mean_recall: number;
  empirical_min_recall: number;
  empirical_max_recall: number;
}

export interface EffortResponse {
  collection_id: string;
  evidence_scope: string;
  units: Record<string, unknown>;
  summaries: EffortSummaryRow[];
  fold_results: EffortFoldResultRow[];
  curves: EffortCurveRow[];
  random_fold_details: RandomFoldDetailRow[];
}

export interface ShapGlobalImportanceRow {
  collection_id: string;
  run_id: string;
  dataset_id: string;
  feature_name: string;
  folds_present: number;
  mean_abs_shap: number;
  std_abs_shap: number;
  rank: number;
}

export interface ShapFoldImportanceRow {
  collection_id: string;
  run_id: string;
  dataset_id: string;
  fold: number;
  feature_name: string;
  mean_abs_shap: number;
}

export interface ShapLocalExampleRow {
  collection_id: string;
  run_id: string;
  dataset_id: string;
  example_role: "true_positive" | "false_positive" | "false_negative" | string;
  row_id: string;
  group_id: string;
  fold: number;
  true_target: number;
  pred_target: number;
  rf_score: number;
  loc: number;
  base_value: number;
  shap_sum: number;
  top_feature: string;
  top_feature_shap: number;
  shap_vector: Record<string, number>;
}

export interface ExplanationsResponse {
  collection_id: string;
  evidence_scope: string;
  non_causal_note: string;
  global_importance: ShapGlobalImportanceRow[];
  fold_importance: ShapFoldImportanceRow[];
  local_examples: ShapLocalExampleRow[];
}

export interface KmeansByKRow {
  collection_id: string;
  run_id: string;
  dataset_id: string;
  k: number;
  all_seeds_valid: boolean | number;
  valid_silhouette_count: number;
  collapsed_seed_count: number;
  mean_silhouette: number | null;
  std_silhouette: number | null;
  mean_pairwise_ari: number | null;
  min_pairwise_ari: number | null;
  max_pairwise_ari: number | null;
  mean_inertia: number;
  min_smallest_cluster_fraction: number;
}

export interface KmeansPerFitRow {
  collection_id: string;
  run_id: string;
  dataset_id: string;
  k: number;
  seed: number;
  inertia: number;
  n_unique_clusters: number;
  collapsed: boolean | number;
  smallest_cluster_count: number;
  smallest_cluster_fraction: number;
  cluster_sizes_json: string;
  silhouette: number | null;
  silhouette_null_reason: string | null;
  mean_ari_with_other_seeds: number | null;
}

export interface DbscanGridRow {
  collection_id: string;
  run_id: string;
  dataset_id: string;
  min_samples: number;
  eps_percentile: number;
  eps: number;
  n_clusters_excl_noise: number;
  noise_count: number;
  noise_fraction: number;
  non_noise_count: number;
  non_noise_coverage: number;
  largest_cluster_count: number;
  smallest_cluster_count: number;
  cluster_sizes_json: string;
  non_noise_silhouette: number | null;
  silhouette_null_reason: string | null;
  meets_coverage_threshold: boolean | number;
}

export interface ClusterProfileRow {
  collection_id: string;
  run_id: string;
  dataset_id: string;
  algorithm: string;
  method: string;
  cluster_id: number;
  is_noise: boolean | number;
  row_count: number;
  fraction_of_dev: number;
  distinct_predictor_groups: number;
  largest_group_id: string;
  largest_group_rows: number;
  largest_group_share: number;
  defective_count: number;
  non_defective_count: number;
  defect_prevalence: number;
  project_baseline_prevalence: number;
  prevalence_ratio_vs_baseline: number;
  medians: Record<string, number>;
}

export interface ClusterPcaCoordRow {
  dataset_id: string;
  row_id: string;
  pc1: number;
  pc2: number;
  kmeans_cluster: number;
  dbscan_cluster: number;
}

export interface ClusterMembershipRow {
  dataset_id: string;
  row_id: string;
  kmeans_k: number;
  kmeans_seed: number;
  kmeans_cluster: number;
  dbscan_is_qualified_main: boolean | number;
  dbscan_cluster: number;
}

export interface ClustersResponse {
  collection_id: string;
  evidence_scope: string;
  available: boolean;
  reason: string | null;
  kmeans_by_k: KmeansByKRow[];
  kmeans_per_fit: KmeansPerFitRow[];
  dbscan_grid: DbscanGridRow[];
  profiles: ClusterProfileRow[];
  pca_total: number;
  pca_coords: ClusterPcaCoordRow[];
  membership_total: number;
  memberships: ClusterMembershipRow[];
}

export interface FinalModelMetricRow {
  run_id: string;
  dataset_id: string;
  model_id: string;
  display_name: string;
  score_type: string;
  is_selected_model: boolean;
  n_samples: number;
  positive_count: number;
  negative_count: number;
  positive_prevalence: number;
  tp: number;
  fp: number;
  tn: number;
  fn: number;
  average_precision: number | null;
  roc_auc: number | null;
  accuracy: number | null;
  balanced_accuracy: number | null;
  precision: number;
  recall: number;
  f1: number;
  mcc: number;
  fit_time_s: number;
  pred_time_s: number;
}

export interface FinalRuleResultRow {
  run_id: string;
  dataset_id: string;
  shortlist_rank: number;
  pattern_id: string;
  exact_rule_id: string | null;
  status: string;
  status_reason: string;
  dev_count_x: number | null;
  dev_count_x_pos: number | null;
  dev_confidence: number | null;
  dev_lift: number | null;
  test_n: number;
  test_positives: number;
  test_count_x: number | null;
  test_count_x_pos: number | null;
  test_coverage: number | null;
  test_support: number | null;
  test_confidence: number | null;
  test_lift: number | null;
  test_largest_group_frac: number | null;
  test_undefined_reason: string;
}

export interface FinalEffortSummaryRow {
  run_id: string;
  dataset_id: string;
  policy: string;
  eligible_modules: number;
  excluded_nonpositive_loc: number;
  eligible_loc: number;
  budget_loc: number;
  eligible_defective_modules: number;
  modules_reviewed: number;
  spent_loc: number;
  found_defective_modules: number;
  recall_at_20pct_loc: number | null;
}

export interface FinalEffortCurveRow {
  run_id: string;
  dataset_id: string;
  policy: string;
  loc_fraction: number;
  recall: number | null;
}

export interface FinalBootstrapRow {
  run_id: string;
  dataset_id: string;
  metric_name: string;
  point_estimate: number | null;
  ci_low_95: number | null;
  ci_high_95: number | null;
  attempted_draws: number;
  valid_draws: number;
  invalid_reasons: string;
}

export interface FinalTestSummaryResponse {
  schema_version: string;
  evidence_scope: string;
  dataset_id: string;
  run_meta: {
    run_id: string;
    schema_version: string;
    status: string;
    evidence_scope: string;
    freeze_sha256: string;
    freeze_git_commit: string;
    manifest_sha256: string;
    created_at_utc: string;
  };
  models: FinalModelMetricRow[];
  rules: FinalRuleResultRow[];
  effort_summaries: FinalEffortSummaryRow[];
  effort_curves: FinalEffortCurveRow[];
  bootstrap: FinalBootstrapRow[];
}
