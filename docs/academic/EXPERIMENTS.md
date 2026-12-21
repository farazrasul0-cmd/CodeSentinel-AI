# Experimental Design & Execution · Phase 05

**Run ID:** `phase05-dev` (Reproducibility verification: `phase05-dev-repro`)  
**Scope:** Development cross-validation only (`final_holdout_LOCKED` untouched).  
**Environment:** Python `3.12.10`, scikit-learn `1.9.1`, NumPy `2.4.4`, pandas `3.0.3`, seed `42`.

## 1. Research Questions Addressed

- **RQ1:** Which supervised learning algorithm achieves the strongest within-project software defect prediction performance under duplicate-aware 10-fold cross-validation?
- **RQ5:** How does conventional stratified cross-validation affect estimated predictive performance compared with duplicate-aware stratified group validation?

## 2. Experiment Matrix

- **2 Datasets (independent):** KC1 (1,687 dev rows, 955 groups, 261 positives / 15.47%) and JM1 (8,707 dev rows, 7,065 groups, 1,684 positives / 19.34%).
- **2 Validation Protocols:** `group_cv` (10-fold `StratifiedGroupKFold`, 0 shared groups) and `conventional_cv` (10-fold `StratifiedKFold`, comparator only).
- **7 Frozen Models:**
  - `M0_DummyPrior`: `DummyClassifier(strategy="prior")`
  - `M1_DecisionTree`: `DecisionTreeClassifier(criterion="entropy", min_samples_leaf=5, random_state=42)` (scikit-learn CART entropy tree, not ID3/C4.5)
  - `M2_GaussianNB`: `GaussianNB(var_smoothing=1e-9)`
  - `M3_KNN5`: `KNeighborsClassifier(n_neighbors=5, weights="uniform", p=2)` + `StandardScaler`
  - `M4_RBF_SVC`: `SVC(kernel="rbf", C=1.0, gamma="scale", probability=False, random_state=42)` + `StandardScaler` (ranked by signed `decision_function` margin, not probability)
  - `M5_RandomForest`: `RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=1)`
  - `M6_AdaBoost`: `AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1, random_state=42), n_estimators=100, learning_rate=1.0, random_state=42)`
- **Total Fits:** `2 × 2 × 7 × 10 = 280` model fits.
- **Total OOF Predictions:** KC1 (`23,618`) + JM1 (`121,898`) = **145,516** out-of-fold records.

## 3. Evaluation & Selection Rules

- **Primary Metric:** Mean fold Average Precision (`average_precision_score`), reported alongside positive prevalence.
- **Tie-Breaking Policy:** Mean fold AP → Mean fold F1 → Mean fold Recall → fixed model order (`M0`..`M6`).
- **Note on Pooled vs. Fold-Averaged Metrics:** Fold-averaged AP and pooled OOF AP can differ, especially for `M4_RBF_SVC` whose signed decision margins are not calibrated across independently trained folds.
- **Reproducibility:** Repeating the full 280-fit matrix in `phase05-dev-repro` yielded `max_score_diff = 0.0` and `max_ap_diff = 0.0` across all 145,516 OOF predictions.

## 4. CLI Reproduction

```powershell
python -m ml_engine.research compare --dataset all --run-id phase05-dev --figures-dir docs/academic/figures/phase05
```
