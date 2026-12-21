# Data Quality Audit · Phase 03

**Audit Date:** 21 December 2026  
**Scope:** Descriptive, label-agnostic quality audit of verified `kc1.arff` (OpenML 1067 v1) and `jm1.arff` (OpenML 1053 v1). No splits, imputation, scaling, or model fitting were performed.

## 1. Side-by-Side Comparison

| Metric | KC1 (OpenML 1067 v1) | JM1 (OpenML 1053 v1) |
|---|---|---|
| Total original observations | 2,109 | 10,885 |
| Valid labeled observations | 2,109 | 10,885 |
| Quarantined observations (missing target) | 0 | 0 |
| Observation accounting reconciled | Yes (`2,109 = 2,109 + 0`) | Yes (`10,885 = 10,885 + 0`) |
| Defective observations (`1`) | 326 | 2,106 |
| Non-defective observations (`0`) | 1,783 | 8,779 |
| Defect prevalence | 15.46% (`0.154576`) | 19.35% (`0.193477`) |
| Class imbalance ratio (neg : pos) | 5.47 : 1 (`5.4693`) | 4.17 : 1 (`4.1686`) |
| Missing feature cells | 0 | 25 (5 rows × 5 features) |
| Invalid numeric / infinite / negative cells | 0 / 0 / 0 | 0 / 0 / 0 |
| Constant features | None | None |
| Implausible checks (`loc<=0`, `v(g)<1`, `ev(g)>v(g)`, `iv(g)>v(g)`) | 0 | 0 |
| Distinct predictor vectors (`group_id` count) | 1,192 | 8,824 |
| Unique predictor rows (singleton groups) | 1,015 (1,015 groups) | 8,155 (8,155 groups) |
| Identical predictors, identical label | 841 rows (157 groups) | 1,841 rows (581 groups) |
| Identical predictors, conflicting labels | 253 rows (20 groups) | 889 rows (88 groups) |
| Exact duplicate rows (incl. label) | 1,070 rows in 173 groups (897 extra) | 2,628 rows in 655 groups (1,973 extra) |

## 2. Missingness Details

- **KC1:** 0 missing values across all 21 features and `defects`.
- **JM1:** 25 missing cells (`?`) concentrated in 5 observations (`0.0459%` per affected feature): `uniq_Op` (5), `uniq_Opnd` (5), `total_Op` (5), `total_Opnd` (5), and `branchCount` (5).
- **Phase 04 Decision:** Retain all 5 JM1 rows and apply fold-local median imputation (with optional missingness indicator) strictly inside training folds.

## 3. Duplicate & Conflicting-Label Policy

Following Shepperd et al. (2013), identical predictor vectors are **not** assumed to be identical source modules—distinct modules can share identical static metric tuples.
- **No silent deletion or majority voting:** Conflicting-label groups (20 groups / 253 rows in KC1; 88 groups / 889 rows in JM1) are preserved intact.
- **Group-aware splitting in Phase 04:** Every observation carries a deterministic `group_id` derived from its canonical predictor SHA-256 fingerprint (`<dataset>:grp:<fp16>`). Phase 04 will use stratified group k-fold splitting on `group_id` so identical predictor vectors never straddle train/validation/test boundaries.

## 4. Descriptive Figures & Tables

Generated deterministically from verified data under `docs/academic/figures/phase03/`:
- `class_distribution.png` & `class_distribution.csv`
- `missing_values.png` & `missing_values.csv`
- `duplicates_and_conflicts.png` & `duplicates_and_conflicts.csv`
- `dataset_size_comparison.png` & `dataset_size_comparison.csv`
