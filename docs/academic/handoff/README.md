# CodeSentinel AI — Academic Handoff Package (Web Data Mining)

**Working Title:** Software Defect Prediction and Association Rule Mining Using Software Metrics  
**Core Question:** *If reviewers can inspect at most 20% of a project's lines of code, how many defective modules do they find?*

Under a fixed 20% LOC whole-module inspection budget, ranking modules by Random Forest defect score per LOC (`rf_score_per_loc`) found **28/65** (43.08%, 101 modules) defective modules on KC1 and **154/422** (36.49%, 782 modules) on JM1, compared with **22/65** (33.85%, 276 modules) and **141/422** (33.41%, 1,274 modules) for `smallest_first`. While point estimates favored `rf_score_per_loc` (+9.23 pp KC1, +3.08 pp JM1), paired 95% group-bootstrap confidence intervals (`[-6.78, +26.32]` pp and `[-2.00, +8.02]` pp) span zero, so superiority over `smallest_first` is not statistically conclusive.

> **Historical Limitation (Phase 11.1 Audit):** An earlier attempt scored KC1 and another completed KC1 before JM1 parsing failed. The attempt record and output directory were reset between attempts. We report the designated completed run, `phase11-final-v1`. The recorded model choices, thresholds and splits stayed fixed. Strict single access to KC1 was not achieved. A same-workspace replay reported agreement for the outputs it compared. The comparison omitted PR and ROC curves, and an independent clean scoring reproduction remains unverified.

---

## Three Separate Evidence Scopes

1. **Scanner & Fixture Demo (`scanner_demo`):** Uses 9 file-level features (`ml_engine/serialized/defect_model_v1.joblib`, SHA-256 `c6667698...`) and synthetic/fixture illustrations (`AcademicBenchmarksViewer`). Cannot establish empirical accuracy or transfer to KC1/JM1.
2. **Development Study (`development_only`, `dev-v1` / `research-warehouse-v1.1`):** 21 predictors per project on KC1 (1,687 rows, 261 positives) and JM1 (8,707 rows, 1,684 positives) using `phase05-dev-v2`, `phase06-dev`, `phase07-dev-v2`, and `phase08-dev-v2`. Includes 10-fold group-aware CV, conventional CV leakage comparator (RQ5), rule mining (RQ2), TreeSHAP (RQ3), and exploratory clustering.
3. **Final Holdout Evaluation (`final_holdout`, `phase11-final-v1`):** Designated evaluation on locked test partitions (422 KC1, 2,178 JM1). Reports point estimates and 1,000-draw paired group-bootstrap 95% CIs (not 10-fold SD).

---

## Contents

- [REPORT_OUTLINE.md](REPORT_OUTLINE.md) — Editable report outline, polished results, threats to validity, and authorship attribution placeholders.
- [CLAIM_INDEX.md](CLAIM_INDEX.md) — Claim-to-source verification index.
- [OFFLINE_DEMO_GUIDE.md](OFFLINE_DEMO_GUIDE.md) — Windows PowerShell and POSIX offline startup & troubleshooting guide.
- [WALKTHROUGH_AND_QA.md](WALKTHROUGH_AND_QA.md) — Timed 5-minute demonstration script and defense Q&A.
- `tables/` — 8 deterministic CSV source tables generated from saved run outputs.
- `figures/` — 4 deterministic PNG figures generated from saved run outputs.
