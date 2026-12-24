# Academic project status

**Phase 11.1 · PASS (Audit & Hardening) · 24 December 2026**

Completed the Phase 11.1 read-only evidence audit and prospective engineering hardening on `academic/web-data-mining` (original `phase11-final-v1` and `final_test_warehouse.sqlite3` preserved untouched). Independent audit confirmed saved numerical consistency across all 20 CSVs (`a6a6c12b...`, `18,200` predictions), reconstructed the 4-attempt chronology (`c5e4adc6` -> `6abb24e0` -> `f0727e63` -> `192853d5`) with honest single-use and same-workspace reproduction limitations, hardened `final_eval.py` (`finalize_evaluation` fail-closed guard, artifact-only `verify_final_run`, 10-CSV `reproduce_final_run`) and `final_warehouse.py` (no overwrite), and updated the dashboard (`final_holdout_excluded (development views)`, `Final Run: phase11-final-v1`, gated status badge, explicit selected-model checks).

Read-only audit & viewing commands (do not re-run evaluation):
- `python -m ml_engine.research warehouse verify --collection-id dev-v1`
- `python -m ml_engine.research warehouse reconcile --collection-id dev-v1`
- `python -m ml_engine.research finalize-verify --run-dir research/runs/phase11-final-v1` (artifact-only check; never re-run `finalize` on real data)

[Dashboard Guide](DASHBOARD.md) · [Final Freeze](FINAL_FREEZE.md) · [Warehouse & API](WAREHOUSE_AND_API.md) · [Clustering](CLUSTERING.md) · [Review effort & SHAP](REVIEW_EFFORT_AND_SHAP.md) · [Association rules](ASSOCIATION_RULES.md) · [Experiments](EXPERIMENTS.md) · [Model comparison](MODEL_COMPARISON.md) · [Protocol](PROTOCOL.md) · [Decisions](DECISIONS.md) · [Evidence register](EVIDENCE.md) · [Phase 11](phases/11.md) · [Phase 11.1](phases/11.1.md)

Next step: Phase 12 — final report synthesis and presentation packaging.
