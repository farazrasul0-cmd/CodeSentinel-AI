# Review Effort & TreeSHAP Explanations · Phase 07

**Config:** `research/configs/effort_v1.json` (`1.0.0`)  
**Run ID:** `phase07-dev-v2` (supersedes `phase07-dev` for whole-module step curves at 0%–100% LOC; reuses verified `phase07-dev` TreeSHAP artifacts; Source OOF: `phase05-dev-v2`, `M5_RandomForest`, `group_cv`)  
**Scope:** 10 group-aware development folds for KC1 (`1,687` rows, `34,456.1` LOC, `261` defective modules) and JM1 (`8,707` rows, `370,081.1` LOC, `1,684` defective modules). `final_holdout_LOCKED` untouched.

## 1. Frozen Review-Effort Rules

- **Budget:** 20% of eligible positive `loc` per validation fold (`loc > 0`, 0 exclusions in KC1 and JM1).
- **Stopping Rule:** Whole-module prefix walk; stop immediately when the next module exceeds the remaining LOC budget (no fractional credit).
- **Tie-Breaking:** Ascending `row_id`.
- **Target Definition:** Defective modules (`target == 1`, binary), not bug counts.

## 2. RQ3 · Recall at 20% LOC Budget

| Dataset | Policy | Fold Mean Recall ± SD | Pooled Recall | Modules Reviewed | Spent LOC |
|---|---|---|---|---|---|
| KC1 | `rf_score_per_loc` | **37.11% ± 8.49%** | **37.16%** (97 / 261) | 482 / 1,687 | 6,679.1 / 34,456.1 |
| KC1 | `smallest_first` | 33.72% ± 8.46% | 33.72% (88 / 261) | 1,121 / 1,687 | 6,820.1 / 34,456.1 |
| KC1 | `rf_raw_score` | 21.07% ± 5.49% | 21.07% (55 / 261) | 92 / 1,687 | 6,499.1 / 34,456.1 |
| KC1 | `random_baseline` (1,000 perms) | 19.70% ± 0.27% | 19.70% (51.42 / 261) | 341.4 / 1,687 | 6,578.8 / 34,456.1 |
| KC1 | `largest_first` | 8.80% ± 4.05% | 8.81% (23 / 261) | 47 / 1,687 | 6,365.0 / 34,456.1 |
| JM1 | `smallest_first` | **35.63% ± 3.11%** | **35.63%** (600 / 1,684) | 5,272 / 8,707 | 73,800.1 / 370,081.1 |
| JM1 | `rf_score_per_loc` | 35.16% ± 3.55% | 35.15% (592 / 1,684) | 3,393 / 8,707 | 73,762.1 / 370,081.1 |
| JM1 | `random_baseline` (1,000 perms) | 19.96% ± 0.17% | 19.96% (336.17 / 1,684) | 1,743.9 / 8,707 | 73,058.9 / 370,081.1 |
| JM1 | `rf_raw_score` | 12.41% ± 3.16% | 12.41% (209 / 1,684) | 355 / 8,707 | 72,858.1 / 370,081.1 |
| JM1 | `largest_first` | 6.65% ± 2.23% | 6.65% (112 / 1,684) | 186 / 8,707 | 72,725.0 / 370,081.1 |

- **Plain-Language Finding:** On KC1, `rf_score_per_loc` leads (`37.11%` vs. `33.72%` for `smallest_first` and `19.70%` random). On JM1, the simple `smallest_first` baseline (`35.63%`) **slightly outperforms** `rf_score_per_loc` (`35.16%`), though `smallest_first` requires inspecting `5,272` modules vs. `3,393` for `rf_score_per_loc`. Both substantially outperform `rf_raw_score` (`12.41%`), which exhausts the 20% LOC budget on a small number of large modules.

## 3. TreeSHAP Validation Explanations

- **Exact Verification:** Refitted `M5_RandomForest` reproduced `phase05-dev-v2` OOF scores with `max_score_reproduction_diff = 0.00e+00`, and TreeSHAP satisfied additivity (`base_value + sum(shap) == rf_score`) within `8.48e-13`.
- **Global Top 5 Features (`mean |TreeSHAP|` ± SD across 10 folds):**
  - **KC1:** `n` (`0.0224 ± 0.0025`), `v` (`0.0185 ± 0.0032`), `i` (`0.0181 ± 0.0036`), `lOCode` (`0.0177 ± 0.0025`), `loc` (`0.0160 ± 0.0055`).
  - **JM1:** `loc` (`0.0346 ± 0.0022`), `lOBlank` (`0.0301 ± 0.0024`), `branchCount` (`0.0107 ± 0.0011`), `iv(g)` (`0.0103 ± 0.0010`), `v` (`0.0101 ± 0.0013`).
- **Reproducible Local Examples (`shap_local_examples.json`):**
  - KC1: TP `kc1:v1:row:000290` (`score=0.915`, top `total_Opnd +0.0757`), FP `kc1:v1:row:001409` (`score=0.800`, top `uniq_Op +0.0579`), FN `kc1:v1:row:000028` (`score=0.000`, top `i -0.0300`).
  - JM1: TP `jm1:v1:row:001371` (`score=1.000`, top `loc +0.2369`), FP `jm1:v1:row:004373` (`score=0.905`, top `loc +0.1982`), FN `jm1:v1:row:000175` (`score=0.000`, top `loc -0.0423`).
- **Caveat:** Correlated McCabe and Halstead metrics share attribution credit across collinear features (`loc`/`lOCode`/`n`/`v`/`e`/`t`), and TreeSHAP attributions are **not causal**.
