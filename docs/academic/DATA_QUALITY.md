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
| Singleton predictor groups (unique predictor rows) | 1,015 rows (1,015 groups) | 8,155 rows (8,155 groups) |
| Observations in repeated predictor groups (`total - singletons`) | 1,094 rows (51.87%, 177 groups) | 2,730 rows (25.08%, 669 groups) |
| Identical predictors, identical label | 841 rows (157 groups) | 1,841 rows (581 groups) |
| Conflicting-label groups & observations | 253 rows (12.00%, 20 groups) | 889 rows (8.17%, 88 groups) |
| Exact duplicate groups (identical predictors + identical label, size ≥ 2) | 173 groups | 655 groups |
| Observations belonging to exact duplicate groups | 1,070 rows | 2,628 rows |
| Redundant exact-duplicate copies beyond first occurrence | 897 rows | 1,973 rows |

## 2. Missingness Details

- **KC1:** 0 missing values across all 21 features and `defects`.
- **JM1:** 25 missing cells (`?`) concentrated in 5 observations (`0.0459%` per affected feature): `uniq_Op` (5), `uniq_Opnd` (5), `total_Op` (5), `total_Opnd` (5), and `branchCount` (5).
- **Phase 04 Decision:** Retain all 5 JM1 rows and apply fold-local median imputation (with optional missingness indicator) strictly inside training folds.

## 3. Duplicate & Conflicting-Label Policy

Following Shepperd et al. (2013), identical predictor vectors are **not** assumed to be identical source modules—distinct modules can share identical static metric tuples.
- **Terminology & Overlapping Categories:**
  - *Distinct predictor vectors* (`group_id` count) partition all valid observations into disjoint predictor groups: **singleton predictor groups** (1 row) plus **repeated predictor groups** (≥2 rows; KC1: 1,094 rows = 51.87%; JM1: 2,730 rows = 25.08%).
  - Repeated predictor groups split disjointly into *identical predictors with identical labels* (KC1: 157 groups / 841 rows; JM1: 581 groups / 1,841 rows) and *conflicting-label groups* where ≥1 `false` and ≥1 `true` share the same predictor vector (KC1: 20 groups / 253 rows = 12.00%; JM1: 88 groups / 889 rows = 8.17%).
  - *Exact duplicate groups* (identical predictor vector **and** identical label, count ≥ 2) overlap with conflicting-label groups whenever a conflicting group contains ≥2 observations of the same label (e.g., two `false` and one `true` rows). Thus, `exact_duplicate_total_rows` (KC1: 1,070; JM1: 2,628) is larger than `identical_predictor_identical_label_rows` (KC1: 841; JM1: 1,841).
  - *Redundant copies beyond the first occurrence* (`exact_duplicate_total_rows - exact_duplicate_groups`: KC1 = 897; JM1 = 1,973) are **not** deleted.
- **No silent deletion or majority voting:** All original observations and conflicting-label groups are preserved intact.
- **Group-aware splitting & collision check:** Every observation carries a deterministic `group_id` (`<dataset>:grp:<fp16>`) derived from its canonical predictor SHA-256 fingerprint (excluding target labels). Verified **0 hash collisions** between `group_id` and full `predictor_fingerprint` across all 1,192 KC1 groups and 8,824 JM1 groups. Phase 04 will use stratified group k-fold splitting on `group_id` so identical predictor vectors never straddle train/validation/test boundaries.

## 4. Descriptive Figures & Tables

Generated deterministically from verified data under `docs/academic/figures/phase03/`:
- `class_distribution.png` & `class_distribution.csv`
- `missing_values.png` & `missing_values.csv`
- `duplicates_and_conflicts.png` & `duplicates_and_conflicts.csv`
- `dataset_size_comparison.png` & `dataset_size_comparison.csv`
