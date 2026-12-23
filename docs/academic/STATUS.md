# Academic project status

**Phase 09.1 · PASS · 23 December 2026**

The local branch `academic/web-data-mining` continues from Phase 09 commit `88e5bad028be58b4c124b13189176ef47cf1077d`. Hardened the SQLite warehouse (`34` tables, `5` views, `5` indexes) with failure-safe temporary-file `rebuild`, logical content-digest verification on `verify` and `noop`, byte-level partition/OOF/101-curve validation, corrected `audit_repeated_group_rows` (`1,094` KC1, `2,730` JM1), typed Pydantic API response models, and a committed `warehouse reconcile` command (`30/30` checks passed).

Working CLI commands:
- `python -m ml_engine.research cluster --dataset all --run-id phase08-dev-v2 --supersedes-run-id phase08-dev --repro-run-id phase08-dev-v2-repro`
- `python -m ml_engine.research warehouse ingest --collection-id dev-v1`
- `python -m ml_engine.research warehouse verify --collection-id dev-v1`

[Warehouse & API](WAREHOUSE_AND_API.md) · [Clustering](CLUSTERING.md) · [Review effort & SHAP](REVIEW_EFFORT_AND_SHAP.md) · [Association rules](ASSOCIATION_RULES.md) · [Experiments](EXPERIMENTS.md) · [Model comparison](MODEL_COMPARISON.md) · [Protocol](PROTOCOL.md) · [Decisions](DECISIONS.md) · [Evidence register](EVIDENCE.md) · [Phase 09](phases/09.md)

Next step: Phase 10 (Academic Research Dashboard UI) — awaiting explicit supervisory approval. Final holdout remains **LOCKED** until Phase 11.
