# Static Aggregate Study Results (Clean-Clone Reference)

This page summarizes the verified aggregate findings of the **CodeSentinel Web Data Mining** study so readers can inspect the results in a clean clone without requiring the two ignored SQLite research warehouses (`research_warehouse.sqlite3` and `final_test_warehouse.sqlite3`).

All numbers below come directly from the versioned aggregate tables in [docs/academic/handoff/tables/](handoff/tables/) and [docs/academic/handoff/figures/](handoff/figures/). The nine-feature file scanner and synthetic fixture demo are excluded from all 21-predictor empirical results.

---

## 1. Cohort Summary (21 Numeric Predictors)

| Dataset | OpenML ID | Total Modules (Positives) | Development 80% (Positives) | Final Holdout 20% (Positives) | Repeated-Group Rows |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **KC1** | 1067 v1 | 2,109 (326; 15.46%) | 1,687 (261) | 422 (65) | 1,094 (51.87%) |
| **JM1** | 1053 v1 | 10,885 (2,106; 19.35%) | 8,707 (1,684) | 2,178 (422) | 2,730 (25.08%) |

- Across both projects, the designated final evaluation covers **2,600 modules** (`422` KC1 + `2,178` JM1) and **18,200 model predictions** (`7` models × `2,600` modules).
- Source table: [cohort_summary.csv](handoff/tables/cohort_summary.csv)

---

## 2. Final Evaluation: Classification Ranking (RQ1)

Random Forest (`M5_RandomForest`) was pre-selected on group-aware development cross-validation (`AP = 0.4729 ± 0.0693` on KC1; `0.4166 ± 0.0267` on JM1) and achieved the highest Average Precision on both final holdout sets:

| Project | Model | Final AP | Prior Baseline AP | ROC-AUC | F1 | MCC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **KC1** | `M5_RandomForest` | **0.471181** | 0.154028 | 0.7867 | 0.3404 | 0.2921 |
| **JM1** | `M5_RandomForest` | **0.399130** | 0.193756 | 0.7209 | 0.2308 | 0.1954 |

![Final Evaluation Average Precision Comparison](handoff/figures/fig1_final_model_ap_comparison.png)

- Source tables: [dev_model_comparison.csv](handoff/tables/dev_model_comparison.csv), [final_model_comparison.csv](handoff/tables/final_model_comparison.csv)

---

## 3. Final Evaluation: 20% LOC Whole-Module Review Effort (RQ3)

At a strict whole-module **20% lines-of-code (LOC)** budget:

| Project | Policy | Found / Eligible Positives | Recall @ 20% LOC | Modules Reviewed |
| :--- | :--- | ---: | ---: | ---: |
| **KC1** | **RF Score / LOC** | **28 / 65** | **43.08%** | 101 / 422 |
| **KC1** | Smallest First | 22 / 65 | 33.85% | 276 / 422 |
| **KC1** | RF Raw Score | 15 / 65 | 23.08% | 19 / 422 |
| **KC1** | Random (1,000 orderings) | 12.748 / 65 | 19.61% | 84 / 422 |
| **JM1** | **RF Score / LOC** | **154 / 422** | **36.49%** | 782 / 2,178 |
| **JM1** | Smallest First | 141 / 422 | 33.41% | 1,274 / 2,178 |
| **JM1** | RF Raw Score | 63 / 422 | 14.93% | 75 / 2,178 |
| **JM1** | Random (1,000 orderings) | 83.991 / 422 | 19.90% | 434 / 2,178 |

- **Paired 1,000-draw group-bootstrap 95% CIs (RF Score/LOC minus Smallest-First):**
  - **KC1:** `+9.23 pp` (`[−6.78, +26.32] pp`)
  - **JM1:** `+3.08 pp` (`[−2.00, +8.02] pp`)
  - Because both 95% confidence intervals span zero, neither superiority nor equivalence over `smallest_first` is statistically established.

![Final Whole-Module Review Effort Curves](handoff/figures/fig2_final_effort_curves.png)

- Source tables: [final_effort_20pct.csv](handoff/tables/final_effort_20pct.csv), [final_bootstrap_ci.csv](handoff/tables/final_bootstrap_ci.csv)

---

## 4. Association Rules & Methodological Notes

- **Apriori vs. FP-Growth:** 100% frequent-itemset and support-count parity across all 20 development dataset-fold pairs (`6.8×` median speedup on KC1, `11.5×` on JM1).
- **Representative Final Shortlist Rules:**
  - KC1 `#4` (`ev(g)>1 & loc>17 => defects=1`): `15 / 45` (`33.33%` confidence, lift `2.1641`).
  - JM1 `#1` (`ev(g)>1 & loc>34 & v(g)>5 => defects=1`): `144 / 382` (`37.70%` confidence, lift `1.9456`).
- **Evaluation History Disclosure:** During final evaluation, KC1 was scored across prior attempts that failed later on JM1; attempt state was reset between runs while recorded model choices, thresholds, and splits remained fixed. A same-workspace replay matched 8 CSVs per project without PR/ROC curves and was not retained, so independent clean scoring reproduction remains unverified. See [FINAL_FREEZE.md](FINAL_FREEZE.md) and [EVIDENCE.md](EVIDENCE.md).
