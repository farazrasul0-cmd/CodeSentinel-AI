# Claim-to-Source Verification Index

| Claim / Output | Scope | Source Run / Artifact | Source Table / Figure |
|---|---|---|---|
| KC1 (1067 v1: 2,109 -> 1,687 dev / 422 final; 261 / 65 pos) | Provenance | `kc1.manifest.json`, `kc1.partition.manifest.json` | `tables/cohort_summary.csv` |
| JM1 (1053 v1: 10,885 -> 8,707 dev / 2,178 final; 1,684 / 422 pos) | Provenance | `jm1.manifest.json`, `jm1.partition.manifest.json` | `tables/cohort_summary.csv` |
| Development CV model means, SDs & RQ5 leakage shift | `development_only` | `research/runs/phase05-dev-v2/model_summary.csv` | `tables/dev_model_comparison.csv`, `figures/fig4_dev_leakage_rq5.png` |
| Development rule shortlist, cut points & Apriori/FP-Growth parity | `development_only` | `research/runs/phase06-dev/shortlist.json`, `parity_summary.csv` | `tables/dev_rules_shortlist.csv` |
| Development TreeSHAP local examples (`kc1:v1:row:000028` FN, etc.) | `development_only` | `research/runs/phase07-dev-v2/shap_local_examples.json` | `tables/dev_shap_examples.csv` |
| Final 7-model metrics (`18,200` preds, AP, F1, TP/FP/TN/FN) | `final_holdout` | `research/runs/phase11-final-v1/{kc1,jm1}/final_model_metrics.csv` | `tables/final_model_comparison.csv`, `figures/fig1_final_model_ap_comparison.png` |
| Final 5 shortlist rules (`ev(g)=HIGH & loc=HIGH`, JM1 rank 1, etc.) | `final_holdout` | `research/runs/phase11-final-v1/{kc1,jm1}/final_rule_results.csv` | `tables/final_rules_summary.csv` |
| Final 20% LOC effort & step curves (28/65 KC1; 154/422 JM1) | `final_holdout` | `research/runs/phase11-final-v1/{kc1,jm1}/final_effort_*.csv` | `tables/final_effort_20pct.csv`, `figures/fig2_final_effort_curves.png` |
| Final paired group-bootstrap 95% CIs (1,000/1,000 valid draws) | `final_holdout` | `research/runs/phase11-final-v1/{kc1,jm1}/final_bootstrap_summary.csv` | `tables/final_bootstrap_ci.csv`, `figures/fig3_final_effort_20pct_ci.png` |
| 4-attempt chronology & unretained same-workspace replay (`task-1884`) | Audit | `task-1857..1884.log`, `docs/academic/phases/11.1.md` | `docs/academic/phases/11.1.md` |
| 9-feature scanner demo & fixture benchmark | `scanner_demo` | `ml_engine/serialized/defect_model_v1.joblib`, `evaluator.py` | Separate UI tabs only |
