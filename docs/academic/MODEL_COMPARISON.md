# Model Comparison & RQ5 Findings · Phase 05

**Source Run:** `phase05-dev` (280 fits, 145,516 development OOF predictions; `final_holdout_LOCKED` untouched).

## 1. RQ1 · KC1 Group-Aware 10-Fold CV (Prevalence = 0.1547)

| Rank | Model | Mean AP ± SD | ROC-AUC | F1 | Precision | Recall | MCC | Pooled AP | TP / FP / TN / FN |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `M5_RandomForest` | **0.4729 ± 0.0693** | 0.7974 | 0.3658 | 0.5082 | 0.3067 | 0.3019 | 0.4453 | 80 / 93 / 1333 / 181 |
| 2 | `M6_AdaBoost` | 0.4607 ± 0.0772 | 0.7917 | 0.2658 | 0.6271 | 0.1726 | 0.2715 | 0.4383 | 45 / 28 / 1398 / 216 |
| 3 | `M4_RBF_SVC` | 0.4266 ± 0.0574 | 0.6759 | 0.2240 | 0.6053 | 0.1420 | 0.2369 | 0.3963 | 37 / 24 / 1402 / 224 |
| 4 | `M2_GaussianNB` | 0.4247 ± 0.0870 | 0.7937 | 0.3895 | 0.4308 | 0.3642 | 0.2922 | 0.3971 | 95 / 132 / 1294 / 166 |
| 5 | `M3_KNN5` | 0.3258 ± 0.0699 | 0.6906 | 0.2914 | 0.4611 | 0.2303 | 0.2282 | 0.2767 | 60 / 97 / 1329 / 201 |
| 6 | `M1_DecisionTree` | 0.2989 ± 0.0490 | 0.6306 | 0.3262 | 0.3693 | 0.3028 | 0.2241 | 0.2794 | 79 / 136 / 1290 / 182 |
| 7 | `M0_DummyPrior` | 0.1547 ± 0.0016 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.1540 | 0 / 0 / 1426 / 261 |

## 2. RQ1 · JM1 Group-Aware 10-Fold CV (Prevalence = 0.1934)

| Rank | Model | Mean AP ± SD | ROC-AUC | F1 | Precision | Recall | MCC | Pooled AP | TP / FP / TN / FN |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `M5_RandomForest` | **0.4166 ± 0.0267** | 0.7192 | 0.3005 | 0.5451 | 0.2085 | 0.2510 | 0.4121 | 351 / 295 / 6728 / 1333 |
| 2 | `M6_AdaBoost` | 0.3958 ± 0.0297 | 0.7167 | 0.1419 | 0.6048 | 0.0820 | 0.1663 | 0.3971 | 138 / 97 / 6926 / 1546 |
| 3 | `M4_RBF_SVC` | 0.3770 ± 0.0400 | 0.6331 | 0.1748 | 0.6118 | 0.1028 | 0.1924 | 0.3679 | 173 / 112 / 6911 / 1511 |
| 4 | `M2_GaussianNB` | 0.3609 ± 0.0253 | 0.6632 | 0.2312 | 0.4935 | 0.1520 | 0.1905 | 0.3562 | 256 / 263 / 6760 / 1428 |
| 5 | `M3_KNN5` | 0.3098 ± 0.0313 | 0.6577 | 0.3105 | 0.3925 | 0.2608 | 0.1895 | 0.3007 | 439 / 717 / 6306 / 1245 |
| 6 | `M1_DecisionTree` | 0.2958 ± 0.0287 | 0.6248 | 0.3333 | 0.3565 | 0.3142 | 0.1870 | 0.2935 | 529 / 956 / 6067 / 1155 |
| 7 | `M0_DummyPrior` | 0.1934 ± 0.0006 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.1930 | 0 / 0 / 7023 / 1684 |

- **Provisional Candidates:** `M5_RandomForest` ranks #1 by mean fold AP on both KC1 (`0.4729`) and JM1 (`0.4166`), and is also the fixed model for Phase 07 review-effort evaluation.

## 3. RQ5 · Conventional vs. Group-Aware CV (`Δ = Conventional − Group-Aware`)

| Dataset | Model | Group AP | Conv AP | ΔAP (pp) | ΔROC-AUC (pp) | ΔF1 (pp) | ΔPrec (pp) | ΔRec (pp) |
|---|---|---|---|---|---|---|---|---|
| KC1 | `M0_DummyPrior` | 0.1547 | 0.1547 | +0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| KC1 | `M1_DecisionTree` | 0.2989 | 0.3127 | +1.37 | +3.38 | +1.87 | +2.01 | +1.11 |
| KC1 | `M2_GaussianNB` | 0.4247 | 0.4041 | -2.06 | -0.49 | -0.80 | -1.50 | -0.78 |
| KC1 | `M3_KNN5` | 0.3258 | 0.2863 | -3.95 | -0.25 | +1.95 | -9.74 | +4.56 |
| KC1 | `M4_RBF_SVC` | 0.4266 | 0.4442 | +1.76 | +0.75 | +1.00 | +3.45 | +0.73 |
| KC1 | `M5_RandomForest` | 0.4729 | 0.4985 | **+2.55** | +2.54 | +2.88 | +6.05 | +0.37 |
| KC1 | `M6_AdaBoost` | 0.4607 | 0.4574 | -0.32 | +0.21 | +1.51 | +8.39 | +1.13 |
| JM1 | `M0_DummyPrior` | 0.1934 | 0.1934 | +0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| JM1 | `M1_DecisionTree` | 0.2958 | 0.3048 | +0.91 | +0.38 | +0.50 | +0.80 | +0.17 |
| JM1 | `M2_GaussianNB` | 0.3609 | 0.3601 | -0.08 | -0.06 | +0.05 | -0.28 | -0.00 |
| JM1 | `M3_KNN5` | 0.3098 | 0.2975 | -1.24 | +0.83 | +1.77 | -1.07 | +2.79 |
| JM1 | `M4_RBF_SVC` | 0.3770 | 0.3830 | +0.60 | +0.05 | +1.34 | +2.74 | +0.83 |
| JM1 | `M5_RandomForest` | 0.4166 | 0.4582 | **+4.17** | +3.42 | +4.07 | +1.79 | +3.73 |
| JM1 | `M6_AdaBoost` | 0.3958 | 0.3943 | -0.15 | +0.00 | +0.23 | +1.81 | +0.11 |

### Interpretation & Error Analysis Summary
- **High-capacity ensemble inflation:** `M5_RandomForest` shows substantial optimism under conventional CV (+2.55 pp AP on KC1; +4.17 pp AP on JM1). On JM1, `M5_RandomForest` achieves AP `0.5113` on `in_training_group` rows (8.02% prevalence) vs. `0.4405` on `absent_from_training_group` rows (22.95% prevalence).
- **Non-uniform effects:** `M3_KNN5` drops in AP under conventional CV (-3.95 pp on KC1, -1.24 pp on JM1), reflecting conflicting-label neighbors and subgroup prevalence differences (KC1 `in_training_group` prevalence = 3.02%) rather than uniform inflation. Note that low positive prevalence shifts the random/baseline AP and affects precision-recall interpretation, while perfect ranking remains capable of achieving AP = 1.0.
- **Fold-Averaged vs. Pooled Aggregation:** Fold-averaged metrics weight each of the 10 folds equally, whereas pooled OOF metrics weight by fold sample/positive counts and evaluate a single threshold/ranking across all folds. For `M5_RandomForest` on KC1 (`TP=80, FP=93, TN=1333, FN=181`), pooled Precision = `80/173 = 0.4624`, Recall = `80/261 = 0.3065`, and F1 = `160/434 = 0.3687` (vs. fold means `0.5082`, `0.3067`, `0.3658`). For `M6_AdaBoost` on KC1 (`TP=45, FP=28, TN=1398, FN=216`), fold 0 has 27 positives while folds 1–9 have 26 positives each, so the unweighted arithmetic mean of fold recalls is `0.17264957...` (`0.1726` to 4 decimal places) while pooled recall is `45/261 = 0.17241379...` (`0.1724`).
- **Error Analysis (`M5_RandomForest` `group_cv`):**
  - KC1: 80 TP, 93 FP, 1,333 TN, 181 FN; 165 of the 181 misses were shared across ≥5 models; 20 FN and 2 FP occurred in conflicting-label groups (241 dev rows).
  - JM1: 351 TP, 295 FP, 6,728 TN, 1,333 FN; 1,203 of the 1,333 misses were shared across ≥5 models; 107 FN and 4 FP occurred in conflicting-label groups (652 dev rows).
