# Academic project status

**Phase 09.2 · PASS · 23 December 2026**

The local branch `academic/web-data-mining` continues from Phase 09.1 commit `b67ebbcc6c49e125ad9907f5ead44a87bfd8684c`. Upgraded the warehouse contract to `research-warehouse-v1.1` with full 32-table integrity verification (`COLLECTION_SCOPED_TABLES`), multi-collection replacement refusal, frozen `protocol_sha256` binding, and full 36-check Source-SQL-API reconciliation (`36/36` passed).

Working CLI commands:
- `python -m ml_engine.research cluster --dataset all --run-id phase08-dev-v2 --supersedes-run-id phase08-dev --repro-run-id phase08-dev-v2-repro`
- `python -m ml_engine.research warehouse ingest --collection-id dev-v1`
- `python -m ml_engine.research warehouse verify --collection-id dev-v1`

[Warehouse & API](WAREHOUSE_AND_API.md) · [Clustering](CLUSTERING.md) · [Review effort & SHAP](REVIEW_EFFORT_AND_SHAP.md) · [Association rules](ASSOCIATION_RULES.md) · [Experiments](EXPERIMENTS.md) · [Model comparison](MODEL_COMPARISON.md) · [Protocol](PROTOCOL.md) · [Decisions](DECISIONS.md) · [Evidence register](EVIDENCE.md) · [Phase 09](phases/09.md)

Next step: Phase 10 (Academic Research Dashboard UI) — awaiting explicit supervisory approval. Final holdout remains **LOCKED** until Phase 11.
