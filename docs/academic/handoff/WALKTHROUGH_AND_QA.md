# Timed 5-Minute Walkthrough & Defense Q&A

---

## Timed 5-Minute Walkthrough

- **0:00–0:40 · The 20% Question, Provenance & Leakage:** Open **Research -> Review Effort** (or `figures/fig4_dev_leakage_rq5.png` backup). State the core question (*"If reviewers can inspect at most 20% of LOC, how many defective modules do they find?"*). Note KC1 (2,109 -> 1,687 dev / 422 final) and JM1 (10,885 -> 8,707 dev / 2,178 final), and explain that >51% of KC1 rows belong to repeated predictor groups, requiring group-aware splits (`group_cv`).
- **0:40–1:40 · AP vs. Baseline & Development FN Explanation:** Open **Model Comparison** (`phase05-dev-v2`) and **Explanations** (`phase07-dev-v2`). Highlight `M5_RandomForest` leading AP (`0.4729` KC1, `0.4166` JM1) and show development false negative `kc1:v1:row:000028` (`rf_score=0.0`, negative TreeSHAP shifts on `i`, `total_Opnd`, `n`, `v`—correlated and non-causal).
- **1:40–2:35 · Hand-Calculating KC1 Rule Lift:** Open **Association Rules** / **Final Test (Phase 11)** (`tables/final_rules_summary.csv`). Walk through KC1 Rank #4 (`ev(g)=HIGH & loc=HIGH => defects=1`, cuts `ev(g)>1`, `loc>17`): `45` matches out of `422` (`10.66%` coverage), `15` defective (`3.55%` support), confidence `15/45 = 33.33%`, lift `(15/45)/(65/422) ≈ 2.1641`.
- **2:35–4:05 · Fixed 20% Budget & Bootstrap Intervals:** On **Final Test (Phase 11)** (`figures/fig2_final_effort_curves.png`, `fig3_final_effort_20pct_ci.png`), compare KC1 (`28/65 = 43.08%` in 101 modules vs. `22/65 = 33.85%` in 276) and JM1 (`154/422 = 36.49%` in 782 modules vs. `141/422 = 33.41%` in 1,274). Emphasize whole-module prefix stopping and paired 95% CIs (`[-6.78, +26.32]` pp KC1, `[-2.00, +8.02]` pp JM1) both spanning zero.
- **4:05–5:00 · Chronology, Uncertainty & Transfer Limits:** State the Phase 11.1 audit limitation honestly (4 attempts across `c5e4adc6..192853d5`, reset of `kc1` between `task-1875` and `task-1880`, unretained `task-1884` same-workspace replay), and explain why the 9-feature scanner demo cannot claim empirical accuracy from KC1/JM1.

---

## Defense Q&A

1. **Why group-aware splitting?** 51.87% of KC1 and 25.08% of JM1 rows share identical predictor vectors with other rows (including conflicting labels). Row-level splitting leaks identical vectors across train and test.
2. **Why Average Precision (AP) instead of accuracy or F1?** Both datasets are imbalanced (15.46% KC1, 19.35% JM1). AP evaluates ranking across all thresholds, whereas F1 depends on a fixed 0.5 cutoff (e.g., JM1 RF F1 `0.2308` vs. k-NN F1 `0.3237` even though RF AP `0.3991` > k-NN `0.3234`).
3. **Why did conventional CV hurt k-NN?** Conflicting-label duplicates in training folds act as noisy nearest neighbors, lowering k-NN AP (`-3.95` pp KC1) while inflating tree-based `M5_RandomForest` AP (`+2.55` pp KC1, `+4.17` pp JM1).
4. **How was preprocessing kept leakage-free?** Imputation, constant filtering, scaling, and tertile binning were fitted strictly inside each training fold (or development set for final evaluation).
5. **Does `rf_score_per_loc` beat `smallest_first`?** Point estimates are higher (`+9.23` pp KC1, `+3.08` pp JM1), but both 95% group-bootstrap CIs span zero, so superiority is inconclusive.
6. **Are association rules causal?** No. They measure statistical co-occurrence under development tertiles; equal counts (e.g. KC1 ranks #1–#4 at `15/45`) do not prove identical matched rows.
7. **What are the replay and single-access limitations?** `kc1` completed in `task-1875` before `task-1880` reset the record, and `task-1884` deleted its temp replay directory (`require_clean_git=False`, omitting PR/ROC curves).
8. **How is prior scanner work separated?** The 9-feature scanner and fixture demo are isolated in separate UI tabs, models, and routes, with explicit `scanner_demo` / non-empirical disclosures.
