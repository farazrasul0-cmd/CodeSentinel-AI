# Structured Course Report Outline & Polished Results

**Title:** Software Defect Prediction and Association Rule Mining Using Software Metrics  
**Course:** Web Data Mining · Sichuan University

---

## 1. Motivation & Problem Statement
*Opening question:* **If reviewers can inspect at most 20% of a project's lines of code, how many defective modules do they find?**  
Code review time is bounded. Inspecting modules in arbitrary or largest-first order wastes line budget on large, clean modules, whereas ranking by predicted defect density (`score / LOC`) or smallest-first trades off precision, module count, and review overhead.

## 2. Prior Work, New Academic Work & Attribution
- **Prior Baseline (`967613fe`):** FastAPI backend, SQLite fallback, AST parser, 9-feature file scanner (`defect_model_v1.joblib`, SHA-256 `c6667698...`), fixture benchmarks, and React UI. Preserved separately as a non-empirical demonstration.
- **New Academic Pipeline (`ml_engine/research/`, `research/`):** OpenML dataset acquisition & auditing, group-aware partitioning, 7-classifier CV, Apriori/FP-Growth mining, whole-module effort evaluation, TreeSHAP, exploratory clustering, read-only SQLite warehouses, and research dashboard views.
- **AI / Codex Assistance:** Assisted with engineering implementation, refactoring, verification scripts, and documentation drafts under supervisory review.
- **Student-Confirmed Contributions:** `[STUDENT CONFIRMATION REQUIRED: confirm prior-work reuse and AI disclosure rules with Prof. Li, and state the student's own experimental analysis, interpretation, and presentation work.]`

## 3. Data Provenance & Quality (`development_only` + provenance)
- **KC1 (OpenML ID 1067 v1):** 2,109 observations (326 defective, 15.46%), 1,192 distinct predictor vectors, 51.87% rows in repeated groups, 20 conflicting-label groups (253 rows). Split into **1,687** development (261 positives, 955 groups) and **422** final holdout (65 positives, 237 groups).
- **JM1 (OpenML ID 1053 v1):** 10,885 observations (2,106 defective, 19.35%), 8,824 distinct predictor vectors, 25.08% rows in repeated groups, 88 conflicting-label groups (889 rows), 25 missing cells (`?` in ARFF). Split into **8,707** development (1,684 positives, 7,065 groups) and **2,178** final holdout (422 positives, 1,759 groups).
- Source table: [tables/cohort_summary.csv](tables/cohort_summary.csv).

## 4. KDD Workflow & Experimental Design
- **Leakage-Safe Partitioning:** `StratifiedGroupKFold` on canonical predictor `group_id` (`seed=42`). Zero group overlap between development and final holdout, and zero group overlap across 10 group-aware development CV folds.
- **Fold-Local Preprocessing:** Median imputation and constant-feature removal fitted on training folds only; `StandardScaler` applied for `M3_KNN5` and `M4_RBF_SVC`.
- **Frozen Protocol (`frozen_v1.json`):** `M5_RandomForest` selected by mean fold AP on `group_cv`, 20% positive LOC whole-module prefix budget, 5-rule shortlist per project, 1,000-draw paired group bootstrap (`seed=42`).

## 5. Results by Research Question

### RQ1 & RQ5 — Defect Prediction & Duplicate Leakage
On `phase05-dev-v2` (`development_only`), `M5_RandomForest` ranked first on `group_cv` (KC1 mean AP `0.4729 ± 0.0693`; JM1 `0.4166 ± 0.0267`). Conventional stratified CV (`conventional_cv`) leaked 51.10% of KC1 and 24.19% of JM1 development observations across folds, inflating `M5_RandomForest` AP (+2.55 pp KC1, +4.17 pp JM1) while depressing `M3_KNN5` AP (-3.95 pp KC1, -1.24 pp JM1) due to conflicting-label neighbors (`fig4_dev_leakage_rq5.png`).

On the designated final holdout `phase11-final-v1` (`final_holdout`, `18,200` predictions across 7 models × 2,600 modules; `fig1_final_model_ap_comparison.png`):
- **KC1:** `M5_RandomForest` achieved **AP = 0.471181** vs. `M0_DummyPrior` **0.154028** (paired difference `+0.317153`, 95% CI `[0.1849, 0.4550]`), ROC-AUC `0.8351`, F1 `0.433962` (`23/65` recall).
- **JM1:** `M5_RandomForest` achieved **AP = 0.399130** vs. `M0_DummyPrior` **0.193756** (paired difference `+0.205374`, 95% CI `[0.1612, 0.2528]`), ROC-AUC `0.730526`, F1 `0.230769` (`63/422` recall), whereas `M3_KNN5` reached higher threshold F1 (`0.323718`)—illustrating that probability ranking (AP) differs from fixed-0.5 threshold F1.

### RQ2 — Association Rule Mining (`phase06-dev` & `phase11-final-v1`)
Apriori and FP-Growth achieved 100% frequent-itemset parity across all 20 dataset-fold pairs on 6 binned metrics (`loc`, `v(g)`, `ev(g)`, `v`, `d`, `e`), with FP-Growth ~6.8× faster on KC1 and ~11.5× faster on JM1. On final holdout (`phase11-final-v1`):
- **KC1 Rank #4 (`ev(g)=HIGH & loc=HIGH => defects=1`, dev cuts `ev(g)>1`, `loc>17`):** `45` matches (`45/422` coverage), `15` defective (`15/422` support), confidence `15/45 = 0.3333`, lift `(15/45)/(65/422) ≈ 2.1641`. (Ranks #1–#4 share `15/45` counts on KC1; equal counts do not prove identical matched rows.)
- **JM1 Rank #1 (`ev(g)=HIGH & loc=HIGH & v(g)=HIGH => defects=1`):** `144/382` (`confidence = 0.3770`, `lift ≈ 1.9456`). Association rules capture co-occurrence, not causation.

### RQ3 — 20% LOC Review Effort & TreeSHAP (`phase07-dev-v2` & `phase11-final-v1`)
Using whole-module prefix stopping before budget overflow (`fig2_final_effort_curves.png`, `fig3_final_effort_20pct_ci.png`):
- **KC1:** `rf_score_per_loc` found **28/65** (43.08%, 101 modules) vs. `smallest_first` **22/65** (33.85%, 276 modules) and `random_baseline` **12.748/65** (19.61%). Difference: `+9.23 pp`, 95% CI `[-6.78, +26.32]` pp.
- **JM1:** `rf_score_per_loc` found **154/422** (36.49%, 782 modules) vs. `smallest_first` **141/422** (33.41%, 1,274 modules) and `random_baseline` **83.991/422** (19.90%). Difference: `+3.08 pp`, 95% CI `[-2.00, +8.02]` pp.
- Note that on JM1 development CV (`phase07-dev-v2`), `smallest_first` slightly led pooled counts (600 vs. 592), whereas final holdout reversed—consistent with confidence intervals spanning zero. LOC is a review-size proxy, not elapsed human time.
- **Development TreeSHAP Example (`phase07-dev-v2`):** KC1 false negative `kc1:v1:row:000028` (fold 2, `true_target=1`, `rf_score=0.0`, base `0.1536`) had negative contributions from `i` (`-0.0300`), `total_Opnd` (`-0.0276`), `n` (`-0.0196`), and `v` (`-0.0167`). Correlated features share credit; TreeSHAP is non-causal.

## 6. Historical Limitation & Appendix Chronology
An earlier attempt scored KC1 and another completed KC1 before JM1 parsing failed. The attempt record and output directory were reset between attempts. We report the designated completed run, `phase11-final-v1`. The recorded model choices, thresholds and splits stayed fixed. Strict single access to KC1 was not achieved. A same-workspace replay reported agreement for the outputs it compared. The comparison omitted PR and ROC curves, and an independent clean scoring reproduction remains unverified. (See `docs/academic/phases/11.1.md` for tasks `1857`, `1868`, `1875`, `1880`, and `1884`.)

## 7. Threats to Validity & Conclusions
- Two historical NASA/PROMISE C/C++ projects cannot generalize to arbitrary modern repositories or the 9-feature scanner demo.
- Both paired 20% LOC effort CIs span zero; `M5_RandomForest` reliably beats prior prevalence in AP (`+0.3172` KC1, `+0.2054` JM1), while module-level effort superiority over `smallest_first` remains inconclusive.
