# Academic project status

**Phase 09 · PASS · 23 December 2026**

The local branch `academic/web-data-mining` continues from the accepted [Phase 08.1](phases/08.1.md) commit `1a2235c1b33bddcfc6b1fbcee3774e6b415ae0cc`. Built the versioned SQLite analytical warehouse (`research-warehouse-v1.0`, collection `dev-v1` ingesting `phase05-dev-v2`, `phase06-dev`, `phase07-dev-v2`, and `phase08-dev-v2`) and mounted the read-only FastAPI research router under `/api/v1/research/...`.

Working CLI commands:
- `python -m ml_engine.research cluster --dataset all --run-id phase08-dev-v2 --supersedes-run-id phase08-dev --repro-run-id phase08-dev-v2-repro`
- `python -m ml_engine.research warehouse ingest --collection-id dev-v1`
- `python -m ml_engine.research warehouse verify --collection-id dev-v1`

[Warehouse & API](WAREHOUSE_AND_API.md) · [Clustering](CLUSTERING.md) · [Review effort & SHAP](REVIEW_EFFORT_AND_SHAP.md) · [Association rules](ASSOCIATION_RULES.md) · [Experiments](EXPERIMENTS.md) · [Model comparison](MODEL_COMPARISON.md) · [Protocol](PROTOCOL.md) · [Decisions](DECISIONS.md) · [Evidence register](EVIDENCE.md) · [Phase 09](phases/09.md)

Next step: Phase 10 (Academic Research Dashboard UI) — awaiting explicit supervisory approval. Final holdout remains **LOCKED** until Phase 11.
