# Preprocessing Methodology · Phase 05

**Module:** `ml_engine/research/preprocessing.py`  
**Scope:** Fold-local transformations fitted strictly on training observations within each cross-validation fold.

## 1. Input Feature Contract

- **Included Predictors:** The 21 native numeric McCabe and Halstead features from KC1 and JM1 (`feature_allowlist` in `protocol_v1.json`).
- **Excluded Fields:** `defects` (target), `row_id`, `source_row_index`, `group_id`, `predictor_fingerprint`, `exact_row_fingerprint`, and all 9 file-level scanner features.
- **No Global Fitting:** Transformations are never fitted on the full development set, and final holdout observations (`final_holdout_LOCKED`) are never accessed.

## 2. Fold-Local Pipeline Steps

For every `(dataset, protocol, model, fold)` fit:
1. **Median Imputation:** `SimpleImputer(strategy="median")` fitted on `X_train` only, then applied to `X_val`. This handles JM1's 5 observations with missing values in `uniq_Op`, `uniq_Opnd`, `total_Op`, `total_Opnd`, and `branchCount` consistently regardless of whether missingness falls in training or validation.
2. **Constant Feature Removal:** `VarianceThreshold(threshold=0.0)` fitted on `X_train` only to drop zero-variance columns without reading validation distributions.
3. **Standard Scaling (Distance/Margin Models Only):** `StandardScaler()` fitted on `X_train` only for `M3_KNN5` (Euclidean 5-NN) and `M4_RBF_SVC` (RBF-kernel SVC). Tree-based models, GaussianNB, and DummyClassifier operate on unscaled imputed features.

## 3. Excluded Operations

No SMOTE, oversampling, undersampling, class weighting, outlier deletion, or predictive feature selection is applied; natural project class prevalence (KC1: 15.47%, JM1: 19.34% in development) is preserved.
