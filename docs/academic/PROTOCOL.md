# Experimental Protocol · Phase 04

**Protocol Version:** `1.0.0` ([protocol_v1.json](../../research/configs/protocol_v1.json))  
**Seed:** `42`  
**Status:** Leakage-safe partitioning frozen; final holdout **LOCKED** until Phase 11.

## 1. Study Design & Scope

- **Datasets:** `kc1` (OpenML 1067 v1, 2,109 modules) and `jm1` (OpenML 1053 v1, 10,885 modules) are evaluated **independently** and never combined.
- **Prediction Unit:** Individual software module (`row_id`).
- **Target:** Binary `defects` (`true` → `1` defective, `false` → `0` non-defective).
- **Feature Allowlist:** The 21 native McCabe and Halstead numeric metrics. Target-derived fields, identifiers (`row_id`, `group_id`, fingerprints), and the 9 file-level scanner features are excluded.

## 2. Primary Partitioning (~80% Development / ~20% Locked Holdout)

- **Algorithm:** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped by canonical predictor `group_id` (`<dataset>:grp:<fp16>`).
- **Holdout Selection:** Fold `0` is designated `final_holdout_LOCKED`; folds `1..4` form `development`.
- **Group Integrity:** Observations with identical predictor vectors—including conflicting-label groups—are assigned to the exact same `group_id` and never cross between `development` and `final_holdout_LOCKED`.
- **Lock Rule:** `final_holdout_LOCKED` must not be used for exploratory plots, imputation/scaling fitting, feature selection, hyperparameter choices, or model selection prior to Phase 11.

## 3. Development Cross-Validation & RQ5 Comparator

- **Primary Development CV:** `StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42)` on `development` rows only (automatically reduced to 5 or 3 only if class/group constraints prevent 10 valid folds).
- **Conventional Stratified CV Comparator (RQ5):** `StratifiedKFold(n_splits=<matched>, shuffle=True, random_state=42)` on `development` rows only. This comparator is **not** used for primary model selection; it exists solely to measure how row-level stratification leaks identical predictor groups across train/validation folds.

## 4. Evaluation & Deferred Preprocessing Rules

- **Primary Metric:** Average Precision (`average_precision`).
- **Secondary Metrics:** F1, Recall, Precision, ROC-AUC.
- **Natural Prevalence:** Preserved without SMOTE or resampling.
- **Fold-Local Preprocessing (Phase 05+):** Median imputation (+ optional missingness indicators for JM1's 5 incomplete rows), constant-column removal, scaling for distance/margin models, and association-rule tertile binning will be fitted strictly inside training folds.
