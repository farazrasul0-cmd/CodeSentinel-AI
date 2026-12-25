# Association Rule Mining & Validation · Phase 06

**Config:** `research/configs/rules_v1.json` (`1.0.0`)  
**Run ID:** `phase06-dev` (Reproducibility run: `phase06-dev-repro`)  
**Scope:** 10 group-aware development folds (`group_cv`) for KC1 and JM1 (`final_holdout_LOCKED` untouched).

## 1. Methodology & Frozen Settings

- **Selected Features (6):** `loc` (McCabe LOC), `v(g)` (cyclomatic complexity), `ev(g)` (essential complexity), `v` (Halstead volume), `d` (Halstead difficulty), `e` (Halstead effort).
- **Fold-Local Quantile Binning:** Training-only tertiles (`1/3`, `2/3` quantiles, linear interpolation) with deduplicated cut points (`2_bin`: `LOW`/`HIGH` when `q1 == q2`; `CONST` for zero-variance; `MISSING` for `NaN`).
- **Thresholds:** `min_support = 0.02`, `min_joint_count = 20` (`effective_min_count = max(20, ceil(0.02 * N_train))` → `31` for KC1, `157` for JM1), `min_confidence = 0.30`, `lift > 1.0`, `1..3` predictor items, consequent `defects=1` only.
- **Algorithms:** Pure-Python level-wise **Apriori** and **FP-Growth** verified against an independent exhaustive 1..4-itemset counter across all 20 `(dataset, fold)` pairs (`100%` exact parity).

## 2. Results Summary

- **Parity:** All **20 / 20** dataset-fold pairs achieved exact frequent-itemset parity (`KC1`: 613–654 itemsets/fold; `JM1`: 889–912 itemsets/fold).
- **Runtime (1 warmup + 5 alternating reps):**
  - **KC1:** Apriori median `238.28 ms` vs. FP-Growth median `34.90 ms` (~6.8× faster).
  - **JM1:** Apriori median `1,451.98 ms` vs. FP-Growth median `125.99 ms` (~11.5× faster).
- **Shortlist (`>= 6/10` training folds, `>= 5` evaluable val folds, `median_val_lift > 1.0`, top 5):**
  - **KC1 (467 fold rules, 290 non-redundant, 113 total patterns across both projects):**
    1. `d=HIGH & ev(g)=HIGH & loc=HIGH => defects=1` (10/10 folds, median val lift `2.6614`, conf `0.4107`, cov `0.1220`, non-redundant in 4/10 folds)
    2. `e=HIGH & ev(g)=HIGH & loc=HIGH => defects=1` (10/10 folds, median val lift `2.6614`, conf `0.4107`, redundant superset of #4)
    3. `ev(g)=HIGH & loc=HIGH & v(g)=HIGH => defects=1` (10/10 folds, median val lift `2.6614`, conf `0.4107`, redundant superset of #4)
    4. `ev(g)=HIGH & loc=HIGH => defects=1` (10/10 folds, **non-redundant in 10/10 folds**, median val lift `2.6614`, conf `0.4107`, 216 val matches / 81 positive)
    5. `d=HIGH & ev(g)=HIGH & v(g)=HIGH => defects=1` (10/10 folds, median val lift `2.5691`, conf `0.3964`, 227 val matches / 86 positive)
  - **JM1 (510 fold rules, 269 non-redundant):**
    1. `ev(g)=HIGH & loc=HIGH & v(g)=HIGH => defects=1` (10/10 folds, **non-redundant in 10/10 folds**, median val lift `2.0062`, conf `0.3874`, cov `0.1712`, 1,491 val matches / 576 positive)
    2. `d=LOW & loc=HIGH => defects=1` (10/10 folds, **non-redundant in 10/10 folds**, median val lift `1.9650`, conf `0.3810`, 468 val matches / 186 positive)
    3–5. `d=LOW & e=LOW & loc=HIGH => defects=1`, `d=LOW & loc=HIGH & v=LOW => defects=1`, `e=LOW & loc=HIGH & v=LOW => defects=1` (10/10 folds, median val lift `1.9635`, redundant supersets of #2)

## 3. Worked Teaching Example (Oral Defense Reference)

On the 6-transaction teaching fixture (`test_apriori_fpgrowth_exhaustive_parity_and_hand_calculation`, `min_count = 2`):
- **Transactions:** `T1,T2: {loc=HIGH, v(g)=HIGH, defects=1}`, `T3: {loc=HIGH, v(g)=LOW, defects=1}`, `T4: {loc=HIGH, v(g)=LOW, defects=0}`, `T5,T6: {loc=LOW, v(g)=LOW, defects=0}`.
- **Apriori Pruning:** `L1` drops items with count `< 2`; in `L2 -> C3`, `{loc=LOW, v(g)=LOW, defects=1}` is pruned before scanning because `{loc=LOW, defects=1}` (count `0 < 2`) is not in `L2`. FP-Growth produces the exact same frequent itemset dictionary.
- **Hand Calculation (`loc=HIGH => defects=1`):** `N = 6`, `pos = 3` (`prevalence = 0.5`), `count(loc=HIGH) = 4`, `count(loc=HIGH & defects=1) = 3`:
  - `support = 3 / 6 = 0.50`
  - `confidence = 3 / 4 = 0.75`
  - `lift = 0.75 / 0.50 = 1.50`

## 4. Methodological Caveats

- **Association vs. Prediction:** Association rules measure local co-occurrence (`P(defects=1 | X)` relative to cohort prevalence) and do **not** imply causation or replace calibrated/ranked classifiers.
- **Dependence on Preprocessing:** Rules depend on training-fold tertile cut points; `ev(g)` often collapses into 2 bins (`q1 == q2 == 1.0`).
- **Repeated-Group Dominance:** In KC1 validation folds, the single largest predictor group accounted for up to `40.0%` (`0.40`, median `0.0556`) of a rule's matching rows (JM1 max `13.79%`, median `1.69%`), underscoring why `covered_groups` is reported alongside row counts.
